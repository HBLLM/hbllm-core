"""Pure-Native HBLLM Continuous Speech Grounding Engine (Zero LLMs, Zero Third-Party ASR).

Built strictly on HBLLM's three-layer cognitive architecture:
  - Layer 0: Pure-Rust ``hbllm_perception_rs`` cochlear MFCC+Δ CMVN & DTW ALUs
    (with matching pure-Python NumPy fallbacks).
  - Layer 1: Universal articulatory-phonetic priors (``hbllm/hcir/seed/phonetic_priors.yaml``)
    mapping acoustic frames into language-agnostic articulatory manner sequences.
  - Layer 2: Experience-learned spoken word prototypes stored transactionally on
    ``AcousticConceptNode``s inside HCIR, continuous multi-word decoding via subsequence DTW
    + non-maximum suppression, and explicit ``UnknownAcousticStructure`` discovery for
    unheard words.
"""

from __future__ import annotations

import hashlib
import io
import math
import uuid
import wave
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import yaml

from hbllm.hcir.graph import HCIREdge
from hbllm.hcir.grounding.contracts.audio_scene import (
    SpeechSpan,
    UnknownAcousticStructure,
)
from hbllm.hcir.nodes import (
    AcousticConceptNode,
    AudioObservationNode,
    ConceptNode,
    HCIREdgeType,
    HypothesisNode,
    NodeLifecycle,
)
from hbllm.hcir.seed.loader import (
    DEFAULT_PHONETIC_PRIORS_YAML_PATH,
    load_phonetic_priors_seed,
)
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Provenance, Scope


@dataclass(frozen=True)
class SpeechFrameDescriptor:
    """Single 10 ms cochlear/articulatory frame matching ``hbllm_perception_rs.SpeechFrame``."""

    t_s: float
    rms: float
    zcr: float
    low_ratio: float
    mid_ratio: float
    high_ratio: float
    flatness: float
    flux: float
    mfcc_cmvn: tuple[float, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "t_s": float(self.t_s),
            "rms": float(self.rms),
            "zcr": float(self.zcr),
            "low_ratio": float(self.low_ratio),
            "mid_ratio": float(self.mid_ratio),
            "high_ratio": float(self.high_ratio),
            "flatness": float(self.flatness),
            "flux": float(self.flux),
            "mfcc_cmvn": [float(v) for v in self.mfcc_cmvn],
        }


@dataclass(frozen=True)
class RecognizedWordHit:
    """Grounded spoken-word hit aligned onto a segment of the incoming waveform."""

    word: str
    concept_id: str
    start_s: float
    end_s: float
    dtw_distance: float
    articulatory_similarity: float
    confidence: float


@dataclass(frozen=True)
class NativeSpeechRecognitionResult:
    """Full outcome of native speech decoding, articulatory tagging, and OOD checks."""

    spans: tuple[SpeechSpan, ...]
    hits: tuple[RecognizedWordHit, ...]
    articulatory_sequence: tuple[str, ...]
    unknown_structures: tuple[UnknownAcousticStructure, ...]
    operations: tuple[TransactionOperation, ...]


@dataclass(frozen=True)
class SpeechSynthesisVerificationResult:
    """Closed-loop speech analysis-by-synthesis check without third-party TTS/ASR."""

    source_articulatory: tuple[str, ...]
    resynthesized_articulatory: tuple[str, ...]
    articulatory_similarity: float
    dtw_distance: float
    synthesized_wav_bytes: bytes
    passed: bool


_FALLBACK_ARTICULATORY_PROTOTYPES: dict[str, dict[str, float]] = {
    "silence": {
        "low_ratio": 0.40,
        "mid_ratio": 0.35,
        "high_ratio": 0.25,
        "zcr": 0.05,
        "flatness": 0.55,
        "flux": 0.02,
        "rel_rms": 0.02,
    },
    "vowel_open": {
        "low_ratio": 0.62,
        "mid_ratio": 0.32,
        "high_ratio": 0.06,
        "zcr": 0.06,
        "flatness": 0.05,
        "flux": 0.08,
        "rel_rms": 0.80,
    },
    "vowel_front": {
        "low_ratio": 0.38,
        "mid_ratio": 0.50,
        "high_ratio": 0.12,
        "zcr": 0.10,
        "flatness": 0.07,
        "flux": 0.09,
        "rel_rms": 0.72,
    },
    "vowel_back": {
        "low_ratio": 0.80,
        "mid_ratio": 0.16,
        "high_ratio": 0.04,
        "zcr": 0.04,
        "flatness": 0.04,
        "flux": 0.07,
        "rel_rms": 0.68,
    },
    "nasal": {
        "low_ratio": 0.86,
        "mid_ratio": 0.11,
        "high_ratio": 0.03,
        "zcr": 0.03,
        "flatness": 0.05,
        "flux": 0.05,
        "rel_rms": 0.42,
    },
    "fricative_sibilant": {
        "low_ratio": 0.06,
        "mid_ratio": 0.22,
        "high_ratio": 0.72,
        "zcr": 0.38,
        "flatness": 0.48,
        "flux": 0.18,
        "rel_rms": 0.30,
    },
    "fricative_soft": {
        "low_ratio": 0.16,
        "mid_ratio": 0.44,
        "high_ratio": 0.40,
        "zcr": 0.26,
        "flatness": 0.52,
        "flux": 0.15,
        "rel_rms": 0.22,
    },
    "plosive_burst": {
        "low_ratio": 0.22,
        "mid_ratio": 0.42,
        "high_ratio": 0.36,
        "zcr": 0.22,
        "flatness": 0.35,
        "flux": 0.42,
        "rel_rms": 0.36,
    },
    "liquid_glide": {
        "low_ratio": 0.56,
        "mid_ratio": 0.34,
        "high_ratio": 0.10,
        "zcr": 0.08,
        "flatness": 0.10,
        "flux": 0.20,
        "rel_rms": 0.52,
    },
}


def _load_default_phonetic_prototypes() -> dict[str, dict[str, float]]:
    if not DEFAULT_PHONETIC_PRIORS_YAML_PATH.is_file():
        return dict(_FALLBACK_ARTICULATORY_PROTOTYPES)
    loaded = yaml.safe_load(DEFAULT_PHONETIC_PRIORS_YAML_PATH.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        return dict(_FALLBACK_ARTICULATORY_PROTOTYPES)
    out: dict[str, dict[str, float]] = {}
    for item in loaded.get("concepts", ()):
        if not isinstance(item, dict):
            continue
        props = item.get("properties") or {}
        cls_name = str(props.get("articulatory_class") or "").strip()
        proto = props.get("articulatory_prototype")
        if cls_name and isinstance(proto, dict):
            out[cls_name] = {str(k): float(v) for k, v in proto.items()}
    return out or dict(_FALLBACK_ARTICULATORY_PROTOTYPES)


def _decode_wav_pcm16_py(wav_bytes: bytes) -> tuple[int, np.ndarray]:
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        sr = int(wf.getframerate())
        channels = int(wf.getnchannels())
        sampwidth = int(wf.getsampwidth())
        raw = wf.readframes(wf.getnframes())
    if sr < 4000 or sampwidth != 2:
        raise ValueError(f"Unsupported WAV format (sr={sr}, sampwidth={sampwidth})")
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if channels == 2:
        arr = 0.5 * (arr[0::2] + arr[1::2])
    elif channels != 1:
        raise ValueError(f"Unsupported channel count {channels}")
    if arr.size == 0:
        raise ValueError("WAV contains zero audio frames")
    return sr, arr


def _cmvn_2d_py(arr: np.ndarray, active_mask: np.ndarray) -> np.ndarray:
    if arr.shape[0] == 0:
        return arr
    use = active_mask if np.any(active_mask) else np.ones(arr.shape[0], dtype=bool)
    sub = arr[use].astype(np.float64)
    mu = np.mean(sub, axis=0)
    sd = np.maximum(np.sqrt(np.var(sub, axis=0)), 1e-4)
    return ((arr.astype(np.float64) - mu) / sd).astype(np.float32)


def _extract_speech_frames_python(
    wav_bytes: bytes, *, noise_suppress: bool = False
) -> list[SpeechFrameDescriptor]:
    """Pure-Python NumPy parity implementation matching ``rust/perception/src/speech_features.rs``."""
    sr, samples = _decode_wav_pcm16_py(wav_bytes)
    target_sr = 16000
    if sr != target_sr and samples.size > 1:
        n_out = max(1, int(round(samples.size * float(target_sr) / float(sr))))
        xp = np.linspace(0.0, 1.0, num=samples.size, dtype=np.float64)
        xq = np.linspace(0.0, 1.0, num=n_out, dtype=np.float64)
        pcm = np.interp(xq, xp, samples.astype(np.float64)).astype(np.float32)
    else:
        pcm = samples.astype(np.float32)

    pcm = pcm - float(np.mean(pcm))
    win = 400
    hop = 160
    n_fft = 512
    n_bins = n_fft // 2 + 1
    n_filters = 20
    n_mfcc = 12

    if pcm.size < win:
        pcm = np.pad(pcm, (0, win - pcm.size))

    pre = np.empty_like(pcm)
    pre[0] = pcm[0]
    if pcm.size > 1:
        pre[1:] = pcm[1:] - 0.97 * pcm[:-1]

    hann = np.hanning(win).astype(np.float32)

    def _hz_to_mel(hz: float) -> float:
        return 2595.0 * math.log10(1.0 + hz / 700.0)

    def _mel_to_hz(mel: float) -> float:
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    m_low = _hz_to_mel(100.0)
    m_high = _hz_to_mel(min(7200.0, 16000.0 * 0.45))
    mel_pts = np.linspace(m_low, m_high, n_filters + 2)
    bin_pts = np.asarray(
        [_mel_to_hz(float(m)) * n_fft / 16000.0 for m in mel_pts], dtype=np.float32
    )
    kf = np.arange(n_bins, dtype=np.float32)
    mel_bank = np.zeros((n_filters, n_bins), dtype=np.float64)
    for m in range(n_filters):
        left, center, right = bin_pts[m], bin_pts[m + 1], bin_pts[m + 2]
        if center > left:
            up = np.where((kf > left) & (kf < center), (kf - left) / (center - left), 0.0)
            mel_bank[m] += up
        if right > center:
            dn = np.where((kf >= center) & (kf < right), (right - kf) / (right - center), 0.0)
            mel_bank[m] += dn

    k_idx = np.arange(1, n_mfcc + 1, dtype=np.float64)[:, None]
    m_idx = np.arange(n_filters, dtype=np.float64)[None, :] + 0.5
    dct_mat = math.sqrt(2.0 / n_filters) * np.cos(math.pi * k_idx * m_idx / n_filters)

    freqs = np.arange(1, n_bins, dtype=np.float32) * (16000.0 / float(n_fft))
    low_sel = freqs < 700.0
    mid_sel = (freqs >= 700.0) & (freqs < 2400.0)
    high_sel = freqs >= 2600.0

    raw_pows: list[np.ndarray] = []
    meta_basic: list[tuple[float, float, float]] = []

    for st in range(0, pcm.size - win + 1, hop):
        seg_raw = pcm[st : st + win]
        rms = float(np.sqrt(np.mean(seg_raw * seg_raw)))
        signs = seg_raw >= 0.0
        zcr = float(np.sum(signs[1:] != signs[:-1]) / float(win - 1))

        win_pre = pre[st : st + win] * hann
        spec = np.fft.rfft(win_pre, n=n_fft)
        pow_spec = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float64)

        raw_pows.append(pow_spec)
        meta_basic.append((float(st) / 16000.0, rms, zcr))

    rms_arr = np.asarray([m[1] for m in meta_basic], dtype=np.float32)
    peak_rms = float(np.max(rms_arr)) if rms_arr.size else 0.0

    noise_pow: np.ndarray | None = None
    noise_rms_est = 0.0
    if noise_suppress and len(raw_pows) >= 6:
        n_quiet = min(len(raw_pows), max(3, int(round(len(raw_pows) * 0.15))))
        quiet_idxs = np.argsort(rms_arr)[:n_quiet]
        noise_rms_est = float(np.mean(rms_arr[quiet_idxs]))
        if noise_rms_est > 0.015 * peak_rms:
            noise_pow = np.mean(np.stack([raw_pows[int(i)] for i in quiet_idxs]), axis=0)
        else:
            noise_rms_est = 0.0

    raw_mfccs: list[np.ndarray] = []
    meta: list[tuple[float, float, float, float, float, float, float, float]] = []
    prev_pnorm: np.ndarray | None = None

    for raw_pow, (t_s, rms, zcr) in zip(raw_pows, meta_basic, strict=True):
        if noise_pow is not None:
            pow_spec = np.maximum(0.10 * raw_pow, raw_pow - 0.75 * noise_pow)
        else:
            pow_spec = raw_pow

        p_pos = pow_spec[1:]
        total_e = float(np.sum(p_pos))
        denom = max(1e-12, total_e)
        low_r = float(np.sum(p_pos[low_sel]) / denom)
        mid_r = float(np.sum(p_pos[mid_sel]) / denom)
        high_r = float(np.sum(p_pos[high_sel]) / denom)
        arith = total_e / float(n_bins - 1)
        geo = float(math.exp(float(np.mean(np.log(p_pos + 1e-12)))))
        flat = max(0.0, min(1.0, geo / max(1e-12, arith)))

        pnorm = p_pos / denom
        if prev_pnorm is not None:
            diff = np.maximum(0.0, pnorm - prev_pnorm)
            flux = float(np.sqrt(np.sum(diff * diff)))
        else:
            flux = 0.0
        prev_pnorm = pnorm

        mel_e = mel_bank @ pow_spec
        log_mel = np.log(mel_e + 1e-8)
        mfcc = (dct_mat @ log_mel).astype(np.float32)

        raw_mfccs.append(mfcc)
        meta.append((t_s, rms, zcr, low_r, mid_r, high_r, flat, flux))

    mfcc_arr = np.vstack(raw_mfccs)
    cmvn_thresh = (
        max(peak_rms * 0.05, noise_rms_est * 1.45)
        if (noise_suppress and noise_rms_est > 0.0)
        else (peak_rms * 0.05)
    )
    active = rms_arr > cmvn_thresh

    c_norm = _cmvn_2d_py(mfcc_arr, active)
    t_len = c_norm.shape[0]
    idx_arr = np.arange(t_len)
    c_tm2 = c_norm[np.maximum(0, idx_arr - 2)]
    c_tm1 = c_norm[np.maximum(0, idx_arr - 1)]
    c_tp1 = c_norm[np.minimum(t_len - 1, idx_arr + 1)]
    c_tp2 = c_norm[np.minimum(t_len - 1, idx_arr + 2)]
    deltas = (2.0 * (c_tp2 - c_tm2) + (c_tp1 - c_tm1)) / 10.0
    dc_norm = _cmvn_2d_py(deltas, active)

    out: list[SpeechFrameDescriptor] = []
    for t, m in enumerate(meta):
        feat = np.concatenate([c_norm[t], 0.7 * dc_norm[t]]).astype(np.float64)
        fn = float(np.sqrt(np.sum(feat * feat)))
        if fn > 1e-9:
            feat = feat / fn
        else:
            feat = np.full(24, 1.0 / math.sqrt(24.0), dtype=np.float64)
        out.append(
            SpeechFrameDescriptor(
                t_s=m[0],
                rms=m[1],
                zcr=m[2],
                low_ratio=m[3],
                mid_ratio=m[4],
                high_ratio=m[5],
                flatness=m[6],
                flux=m[7],
                mfcc_cmvn=tuple(float(v) for v in feat.tolist()),
            )
        )
    return out


def _cosine_dist_py(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise cosine distance matrix `(len(a), len(b))` in `[0.0, 2.0]`."""
    an = np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)
    bn = np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-9)
    sim = np.clip((a / an) @ (b / bn).T, -1.0, 1.0)
    return 1.0 - sim


def _dtw_speech_distance_python(
    seq_a: Sequence[Sequence[float]],
    seq_b: Sequence[Sequence[float]],
    band_ratio: float = 0.30,
) -> float:
    if not seq_a or not seq_b:
        raise ValueError("speech sequences must be non-empty")
    if not math.isfinite(band_ratio) or band_ratio <= 0.0:
        raise ValueError("band_ratio must be positive and finite")
    a = np.asarray(seq_a, dtype=np.float32)
    b = np.asarray(seq_b, dtype=np.float32)
    n, m = a.shape[0], b.shape[0]
    dmat = _cosine_dist_py(a, b)
    radius = int(math.ceil(max(n, m) * band_ratio)) + abs(n - m) + 2
    inf = 1e20
    prev = np.full(m, inf, dtype=np.float64)
    curr = np.full(m, inf, dtype=np.float64)

    prev[0] = 2.0 * float(dmat[0, 0])
    for j in range(1, min(radius, m - 1) + 1):
        prev[j] = prev[j - 1] + float(dmat[0, j])

    for i in range(1, n):
        curr.fill(inf)
        j_center = (i * (m - 1)) // max(1, n - 1)
        j_lo = max(0, j_center - radius)
        j_hi = min(m - 1, j_center + radius)
        for j in range(j_lo, j_hi + 1):
            dij = float(dmat[i, j])
            best = prev[j] + dij
            if j > 0:
                best = min(best, prev[j - 1] + 2.0 * dij, curr[j - 1] + dij)
            curr[j] = best
        prev, curr = curr, prev

    return float(max(0.0, min(2.0, prev[m - 1] / float(n + m))))


def _subsequence_dtw_best_match_python(
    utterance: Sequence[Sequence[float]],
    template: Sequence[Sequence[float]],
) -> tuple[float, int, int]:
    if not utterance or not template:
        raise ValueError("utterance and template must be non-empty")
    u = np.asarray(utterance, dtype=np.float32)
    t = np.asarray(template, dtype=np.float32)
    n, m = u.shape[0], t.shape[0]
    dmat = _cosine_dist_py(u, t)

    prev_cost = np.empty(m, dtype=np.float64)
    curr_cost = np.empty(m, dtype=np.float64)
    prev_start = np.zeros(m, dtype=np.int64)
    curr_start = np.zeros(m, dtype=np.int64)

    prev_cost[0] = 2.0 * float(dmat[0, 0])
    for j in range(1, m):
        prev_cost[j] = prev_cost[j - 1] + float(dmat[0, j])

    min_span = max(1, int(math.floor(m * 0.45)))
    max_span = max(2, int(math.ceil(m * 2.25)))
    inf = 1e20
    best_dist = inf
    best_span = (0, 0)
    fallback_dist = float(prev_cost[m - 1] / float(m + 1))
    fallback_span = (0, 0)
    if min_span <= 1 <= max_span:
        best_dist = fallback_dist

    for i in range(1, n):
        curr_cost[0] = 2.0 * float(dmat[i, 0])
        curr_start[0] = i
        for j in range(1, m):
            dij = float(dmat[i, j])
            c_diag = prev_cost[j - 1] + 2.0 * dij
            c_up = prev_cost[j] + dij
            c_left = curr_cost[j - 1] + dij
            if c_diag <= c_up and c_diag <= c_left:
                curr_cost[j] = c_diag
                curr_start[j] = prev_start[j - 1]
            elif c_up <= c_left:
                curr_cost[j] = c_up
                curr_start[j] = prev_start[j]
            else:
                curr_cost[j] = c_left
                curr_start[j] = curr_start[j - 1]

        st = int(curr_start[m - 1])
        span = i + 1 - st
        norm = float(curr_cost[m - 1] / float(m + span))
        if norm < fallback_dist:
            fallback_dist = norm
            fallback_span = (st, i)
        if min_span <= span <= max_span and norm < best_dist:
            best_dist = norm
            best_span = (st, i)

        prev_cost, curr_cost = curr_cost, prev_cost
        prev_start, curr_start = curr_start, prev_start

    if best_dist >= inf * 0.5:
        return max(0.0, min(2.0, fallback_dist)), fallback_span[0], fallback_span[1]
    return max(0.0, min(2.0, best_dist)), best_span[0], best_span[1]


def extract_speech_frames(
    wav_bytes: bytes, *, use_native: bool = True, noise_suppress: bool = False
) -> list[SpeechFrameDescriptor]:
    """Extract speaker-normalized 10 ms cochlear/articulatory frames from WAV bytes."""
    if use_native:
        try:
            import hbllm_perception_rs  # type: ignore[import-not-found]

            raw = hbllm_perception_rs.extract_speech_frames(
                wav_bytes, noise_suppress=bool(noise_suppress)
            )
            return [
                SpeechFrameDescriptor(
                    t_s=float(f.t_s),
                    rms=float(f.rms),
                    zcr=float(f.zcr),
                    low_ratio=float(f.low_ratio),
                    mid_ratio=float(f.mid_ratio),
                    high_ratio=float(f.high_ratio),
                    flatness=float(f.flatness),
                    flux=float(f.flux),
                    mfcc_cmvn=tuple(float(v) for v in f.mfcc_cmvn),
                )
                for f in raw
            ]
        except ImportError:
            pass
    return _extract_speech_frames_python(wav_bytes, noise_suppress=noise_suppress)


def dtw_speech_distance(
    seq_a: Sequence[Sequence[float]],
    seq_b: Sequence[Sequence[float]],
    *,
    band_ratio: float = 0.30,
    use_native: bool = True,
) -> float:
    """Normalized Sakoe-Chiba DTW distance between two 24-D speech frame sequences."""
    if use_native:
        try:
            import hbllm_perception_rs  # type: ignore[import-not-found]

            a_list = [[float(v) for v in r] for r in seq_a]
            b_list = [[float(v) for v in r] for r in seq_b]
            return float(
                hbllm_perception_rs.dtw_speech_distance(a_list, b_list, band_ratio=band_ratio)
            )
        except ImportError:
            pass
    return _dtw_speech_distance_python(seq_a, seq_b, band_ratio=band_ratio)


def subsequence_dtw_best_match(
    utterance: Sequence[Sequence[float]],
    template: Sequence[Sequence[float]],
    *,
    use_native: bool = True,
) -> tuple[float, int, int]:
    """Locate best matching temporal subsequence `(dist, start_idx, end_idx)` in utterance."""
    if use_native:
        try:
            import hbllm_perception_rs  # type: ignore[import-not-found]

            u_list = [[float(v) for v in r] for r in utterance]
            t_list = [[float(v) for v in r] for r in template]
            dist, st, en = hbllm_perception_rs.subsequence_dtw_best_match(u_list, t_list)
            return float(dist), int(st), int(en)
        except ImportError:
            pass
    return _subsequence_dtw_best_match_python(utterance, template)


def _prototypes_from_workspace(workspace: Any, *, tenant_id: str) -> dict[str, dict[str, float]]:
    protos: dict[str, dict[str, float]] = {}
    graph = workspace.graph if workspace is not None else None
    if graph is not None:
        for node in graph.all_nodes():
            if not isinstance(node, ConceptNode) or node.domain != "phonetic_priors":
                continue
            if node.scope.tenant_id not in (tenant_id, "default"):
                continue
            props = node.properties or {}
            cls_name = str(props.get("articulatory_class") or "").strip()
            proto = props.get("articulatory_prototype")
            if cls_name and isinstance(proto, dict):
                protos[cls_name] = {str(k): float(v) for k, v in proto.items()}
    return protos or _load_default_phonetic_prototypes()


def classify_articulatory_sequence(
    frames: Sequence[SpeechFrameDescriptor],
    prototypes: dict[str, dict[str, float]] | None = None,
    *,
    include_silence: bool = False,
    min_run_frames: int = 1,
) -> tuple[str, ...]:
    """Project raw cochlear frames onto the seeded universal articulatory manner vocabulary."""
    if not frames:
        return ()
    eff_protos = prototypes or _load_default_phonetic_prototypes()
    peak_rms = max(1e-6, max(f.rms for f in frames))
    keys = ("low_ratio", "mid_ratio", "high_ratio", "zcr", "flatness", "flux", "rel_rms")

    runs: list[list[Any]] = []
    for f in frames:
        rel_rms = min(1.0, f.rms / peak_rms)
        if rel_rms < 0.08:
            best_lbl = "silence"
        else:
            vec = {
                "low_ratio": f.low_ratio,
                "mid_ratio": f.mid_ratio,
                "high_ratio": f.high_ratio,
                "zcr": f.zcr,
                "flatness": f.flatness,
                "flux": f.flux,
                "rel_rms": rel_rms,
            }
            best_lbl = "vowel_open"
            best_dist = 1e9
            for cls_name, proto in eff_protos.items():
                if cls_name == "silence":
                    continue
                d = sum((vec[k] - float(proto.get(k, 0.0))) ** 2 for k in keys)
                if d < best_dist:
                    best_dist = d
                    best_lbl = cls_name
        if not include_silence and best_lbl == "silence":
            continue
        if runs and runs[-1][0] == best_lbl:
            runs[-1][1] += 1
        else:
            runs.append([best_lbl, 1])

    if not runs:
        return ()
    min_len = max(1, int(min_run_frames))
    kept = [str(lbl) for lbl, cnt in runs if int(cnt) >= min_len]
    if not kept:
        kept = [str(lbl) for lbl, _ in runs]
    seq: list[str] = []
    for lbl in kept:
        if not seq or seq[-1] != lbl:
            seq.append(lbl)
    return tuple(seq)


def _unicode_char_articulatory_class(ch: str) -> str | None:
    lo = ch.lower()
    if "a" <= lo <= "z":
        if lo in ("s", "z", "x"):
            return "fricative_sibilant"
        if lo in ("f", "v", "h"):
            return "fricative_soft"
        if lo in ("m", "n"):
            return "nasal"
        if lo in ("p", "b", "t", "d", "k", "g", "c", "q"):
            return "plosive_burst"
        if lo in ("l", "r", "w", "y", "j"):
            return "liquid_glide"
        if lo in ("i", "e"):
            return "vowel_front"
        if lo in ("o", "u"):
            return "vowel_back"
        return "vowel_open"

    cp = ord(ch)
    if 0x0D80 <= cp <= 0x0DFF:
        if cp in (0x0DCA, 0x200D):
            return None
        if cp in (0x0D82, 0x0D83, 0x0D9E, 0x0DA4, 0x0DAB, 0x0DB1, 0x0DB8, 0x0D9F, 0x0DA5, 0x0DB9):
            return "nasal"
        if (0x0D89 <= cp <= 0x0D90) or (0x0DD2 <= cp <= 0x0DD4) or (0x0DD9 <= cp <= 0x0DDB):
            return "vowel_front"
        if (
            (0x0D91 <= cp <= 0x0D96)
            or cp == 0x0DD6
            or (0x0DDC <= cp <= 0x0DDF)
            or cp in (0x0DF2, 0x0DF3)
        ):
            return "vowel_back"
        if (0x0D85 <= cp <= 0x0D88) or (0x0DCF <= cp <= 0x0DD1) or cp == 0x0DD8:
            return "vowel_open"
        if 0x0DC1 <= cp <= 0x0DC3:
            return "fricative_sibilant"
        if cp in (0x0DC4, 0x0DC6):
            return "fricative_soft"
        if cp in (0x0DBA, 0x0DBB, 0x0DBD, 0x0DC0, 0x0DC5):
            return "liquid_glide"
        if 0x0D9A <= cp <= 0x0DC6:
            return "plosive_burst"
        return None

    if 0x0B80 <= cp <= 0x0BFF:
        if cp == 0x0BCD:
            return None
        if cp in (0x0B82, 0x0B99, 0x0B9E, 0x0BA3) or (0x0BA8 <= cp <= 0x0BAA):
            return "nasal"
        if (0x0B87 <= cp <= 0x0B8A) or cp in (0x0BC0, 0x0BBF) or (0x0BC6 <= cp <= 0x0BC8):
            return "vowel_front"
        if (0x0B8E <= cp <= 0x0B94) or cp in (0x0BC1, 0x0BC2) or (0x0BCA <= cp <= 0x0BCC):
            return "vowel_back"
        if cp in (0x0B85, 0x0B86, 0x0BBE):
            return "vowel_open"
        if cp == 0x0B9A or (0x0BB6 <= cp <= 0x0BB8):
            return "fricative_sibilant"
        if cp in (0x0B83, 0x0BB9):
            return "fricative_soft"
        if 0x0BAF <= cp <= 0x0BB5:
            return "liquid_glide"
        if 0x0B95 <= cp <= 0x0BA4:
            return "plosive_burst"
        return None

    return None


def text_to_articulatory_sequence(word: str) -> tuple[str, ...]:
    """Universal Unicode grapheme-to-articulatory projection across Latin (en), Sinhala (si) & Tamil (ta)."""
    clean = word.strip()
    if not clean:
        return ()
    seq: list[str] = []
    i = 0
    while i < len(clean):
        ch = clean[i]
        lo = ch.lower()
        if "a" <= lo <= "z" and i + 1 < len(clean) and "a" <= clean[i + 1].lower() <= "z":
            dig = clean[i : i + 2].lower()
            dig_cls: str | None = None
            if dig in ("sh", "ch", "zh"):
                dig_cls = "fricative_sibilant"
            elif dig in ("th", "ph", "gh"):
                dig_cls = "fricative_soft"
            elif dig == "ng":
                dig_cls = "nasal"
            if dig_cls is not None:
                if not seq or seq[-1] != dig_cls:
                    seq.append(dig_cls)
                i += 2
                continue
        cls = _unicode_char_articulatory_class(ch)
        if cls is not None:
            if not seq or seq[-1] != cls:
                seq.append(cls)
            cp = ord(ch)
            is_indic_cons = (0x0D9A <= cp <= 0x0DC6) or (0x0B95 <= cp <= 0x0BB9)
            if is_indic_cons:
                next_cp = ord(clean[i + 1]) if (i + 1) < len(clean) else 0
                has_si_sign = (0x0DCA <= next_cp <= 0x0DDF) or (0x0DF2 <= next_cp <= 0x0DF3)
                has_ta_sign = 0x0BBE <= next_cp <= 0x0BCD
                if (not (has_si_sign or has_ta_sign)) and (not seq or seq[-1] != "vowel_open"):
                    seq.append("vowel_open")
        i += 1
    return tuple(seq)


def articulatory_edit_similarity(seq_a: Sequence[str], seq_b: Sequence[str]) -> float:
    """Normalized Levenshtein similarity between two articulatory manner sequences."""
    la, lb = len(seq_a), len(seq_b)
    if la == 0 and lb == 0:
        return 1.0
    if la == 0 or lb == 0:
        return 0.0
    prev = list(range(lb + 1))
    for i, ca in enumerate(seq_a, start=1):
        curr = [i]
        for j, cb in enumerate(seq_b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    dist = prev[lb]
    return max(0.0, 1.0 - float(dist) / float(max(la, lb)))


def _active_frame_bounds(
    frames: Sequence[SpeechFrameDescriptor],
    *,
    min_rms: float = 0.008,
    min_gap_frames: int = 24,
    min_seg_frames: int = 10,
) -> list[tuple[int, int]]:
    if not frames:
        return []
    rms_vals = [f.rms for f in frames]
    peak = max(rms_vals)
    if peak < min_rms:
        return []
    noise_floor = 0.0
    if len(rms_vals) >= 8:
        sorted_rms = sorted(rms_vals)
        noise_floor = float(
            sorted_rms[max(0, min(len(sorted_rms) - 1, int(0.15 * len(sorted_rms))))]
        )
    thresh = max(min_rms, peak * 0.07)
    if 0.025 * peak < noise_floor < 0.45 * peak:
        thresh = max(thresh, noise_floor * 1.45)
    active = [r >= thresh for r in rms_vals]
    raw: list[tuple[int, int]] = []
    in_seg = False
    st = 0
    for idx, flag in enumerate(active):
        if flag and not in_seg:
            st = idx
            in_seg = True
        elif not flag and in_seg:
            raw.append((st, idx - 1))
            in_seg = False
    if in_seg:
        raw.append((st, len(frames) - 1))

    if not raw:
        return []
    merged: list[tuple[int, int]] = []
    for s_idx, e_idx in raw:
        ps = max(0, s_idx - 2)
        pe = min(len(frames) - 1, e_idx + 2)
        if merged and ps - merged[-1][1] <= min_gap_frames:
            merged[-1] = (merged[-1][0], pe)
        else:
            merged.append((ps, pe))
    return [(s, e) for s, e in merged if (e - s + 1) >= min_seg_frames]


def _downsample_template(
    vectors: Sequence[Sequence[float]], max_frames: int = 80
) -> list[list[float]]:
    if len(vectors) <= max_frames:
        return [[float(v) for v in row] for row in vectors]
    idxs = np.linspace(0, len(vectors) - 1, num=max_frames, dtype=int)
    return [[float(v) for v in vectors[int(i)]] for i in idxs]


def _resample_template(tmpl: Sequence[Sequence[float]], target_len: int) -> np.ndarray:
    arr = np.asarray(tmpl, dtype=np.float32)
    if arr.shape[0] == target_len:
        return arr
    xp = np.linspace(0.0, 1.0, num=arr.shape[0], dtype=np.float64)
    xq = np.linspace(0.0, 1.0, num=target_len, dtype=np.float64)
    cols = [np.interp(xq, xp, arr[:, d]) for d in range(arr.shape[1])]
    return np.stack(cols, axis=1).astype(np.float32)


def _compute_centroid_template(
    templates: Sequence[Sequence[Sequence[float]]],
) -> list[list[float]]:
    valid = [t for t in templates if t]
    if not valid:
        return []
    if len(valid) == 1:
        return [[float(v) for v in row] for row in valid[0]]
    lengths = sorted(len(t) for t in valid)
    target_len = max(4, min(64, int(lengths[len(lengths) // 2])))
    stack = np.stack([_resample_template(t, target_len) for t in valid], axis=0)
    mean_arr = np.mean(stack, axis=0)
    norms = np.maximum(np.linalg.norm(mean_arr, axis=1, keepdims=True), 1e-9)
    mean_arr = mean_arr / norms
    return [[float(v) for v in row] for row in mean_arr.tolist()]


def _prune_diverse_templates(
    templates: list[list[list[float]]],
    *,
    max_keep: int = 12,
    use_native: bool = True,
) -> list[list[list[float]]]:
    if len(templates) <= max_keep:
        return templates
    # Always retain newest and greedy farthest-point DTW diversity across speakers/accents/rates
    chosen_idxs: list[int] = [len(templates) - 1]
    remaining = set(range(len(templates) - 1))
    min_dists: dict[int, float] = {
        idx: dtw_speech_distance(
            templates[idx], templates[chosen_idxs[0]], band_ratio=0.40, use_native=use_native
        )
        for idx in remaining
    }
    while len(chosen_idxs) < max_keep and remaining:
        farthest = max(remaining, key=lambda idx: min_dists[idx])
        chosen_idxs.append(farthest)
        remaining.remove(farthest)
        for idx in remaining:
            d_new = dtw_speech_distance(
                templates[idx], templates[farthest], band_ratio=0.40, use_native=use_native
            )
            if d_new < min_dists[idx]:
                min_dists[idx] = d_new
    chosen_idxs.sort()
    return [templates[i] for i in chosen_idxs]


class NativeSpeechGroundingEngine:
    """Experience-learned, 100% LLM-free native speech grounding & continuous decoder."""

    def seed_phonetic_priors(
        self, workspace: Any, *, tenant_id: str = "default", grant: Any = None
    ) -> int:
        """Hydrate Layer-1 universal articulatory-phonetic priors transactionally."""
        return int(load_phonetic_priors_seed(workspace, tenant_id=tenant_id, grant=grant))

    def learn_spoken_word(
        self,
        workspace: Any,
        wav_bytes: bytes,
        *,
        word: str,
        tenant_id: str,
        speaker_id: str = "",
        lang: str = "en",
        use_native: bool = True,
    ) -> AcousticConceptNode:
        """Learn or refine a speaker-normalized spoken-word prototype in HCIR."""
        if not tenant_id:
            raise ValueError("tenant_id must be non-empty")
        clean_word = word.strip().lower().replace(" ", "_")
        if not clean_word:
            raise ValueError("word must be non-empty")

        frames = extract_speech_frames(wav_bytes, use_native=use_native)
        bounds = _active_frame_bounds(frames, min_gap_frames=40, min_seg_frames=6)
        if bounds:
            st, en = bounds[0][0], bounds[-1][1]
            active_frames = frames[st : en + 1]
        else:
            active_frames = frames

        tmpl = _downsample_template([f.mfcc_cmvn for f in active_frames], max_frames=80)
        protos = _prototypes_from_workspace(workspace, tenant_id=tenant_id)
        art_seq = list(classify_articulatory_sequence(active_frames, protos))

        concept_id = f"spk_word_{tenant_id}_{clean_word}"
        existing = workspace.graph.get_node(concept_id)
        scope = Scope(tenant_id=tenant_id)
        prov = Provenance(
            created_by="native_speech_grounding",
            source_node="native_speech_grounding",
        )

        if isinstance(existing, AcousticConceptNode) and existing.scope.tenant_id == tenant_id:
            struct = dict(existing.structure or {})
            templates = list(struct.get("speech_templates") or [])
            templates.append(tmpl)
            templates = _prune_diverse_templates(templates, max_keep=12, use_native=use_native)
            centroid = _compute_centroid_template(templates)
            art_seqs = list(struct.get("articulatory_sequences") or [])
            if art_seq:
                art_seqs.append(art_seq)
            art_seqs = art_seqs[-12:]
            speakers = list(struct.get("speaker_ids") or [])
            if speaker_id and speaker_id not in speakers:
                speakers.append(speaker_id)
            obs_cnt = int(existing.observation_count or len(templates) - 1) + 1
            struct.update(
                {
                    "speech_templates": templates,
                    "centroid_template": centroid,
                    "articulatory_sequences": art_seqs,
                    "speaker_ids": speakers,
                    "lang": lang,
                    "mean_frames": round(
                        sum(len(t) for t in templates) / max(1, len(templates)), 2
                    ),
                }
            )
            node = AcousticConceptNode(
                id=concept_id,
                scope=scope,
                provenance=prov,
                lifecycle=NodeLifecycle.VALIDATED if obs_cnt >= 2 else NodeLifecycle.OBSERVED,
                label=clean_word,
                semantic_label=clean_word,
                domain="native_speech",
                definition=f"Spoken-word acoustic concept for '{clean_word}' ({lang})",
                sound_type="speech_pattern",
                observation_count=obs_cnt,
                structure=struct,
                confidence=min(0.96, 0.72 + 0.06 * min(4, obs_cnt)),
                properties={
                    **(existing.properties or {}),
                    "semantic_label": clean_word,
                    "lang": lang,
                    "sample_count": obs_cnt,
                },
            )
        else:
            node = AcousticConceptNode(
                id=concept_id,
                scope=scope,
                provenance=prov,
                lifecycle=NodeLifecycle.OBSERVED,
                label=clean_word,
                semantic_label=clean_word,
                domain="native_speech",
                definition=f"Spoken-word acoustic concept for '{clean_word}' ({lang})",
                sound_type="speech_pattern",
                observation_count=1,
                structure={
                    "speech_templates": [tmpl],
                    "centroid_template": tmpl,
                    "articulatory_sequences": [art_seq] if art_seq else [],
                    "speaker_ids": [speaker_id] if speaker_id else [],
                    "lang": lang,
                    "mean_frames": float(len(tmpl)),
                },
                confidence=0.72,
                properties={
                    "semantic_label": clean_word,
                    "lang": lang,
                    "sample_count": 1,
                },
            )

        workspace.commit_operations(
            [TransactionOperation(op=TransactionOp.UPSERT_NODE, node=node)],
            author="native_speech_grounding",
            tenant_id=tenant_id,
        )
        return node

    def _collect_word_concepts(
        self, workspace: Any, *, tenant_id: str
    ) -> list[tuple[AcousticConceptNode, str, list[list[list[float]]], list[list[str]]]]:
        out: list[tuple[AcousticConceptNode, str, list[list[list[float]]], list[list[str]]]] = []
        graph = workspace.graph if workspace is not None else None
        if graph is None:
            return out
        for node in graph.all_nodes():
            if not isinstance(node, AcousticConceptNode):
                continue
            if node.scope.tenant_id != tenant_id or node.lifecycle == NodeLifecycle.FORGOTTEN:
                continue
            struct = node.structure or {}
            raw_tmpls = struct.get("speech_templates")
            if not isinstance(raw_tmpls, list) or not raw_tmpls:
                continue
            word = str(
                node.semantic_label
                or node.properties.get("semantic_label")
                or node.label
                or node.id
            ).strip()
            tmpls: list[list[list[float]]] = []
            for t in raw_tmpls:
                if isinstance(t, list) and t:
                    tmpls.append([[float(v) for v in frame] for frame in t])
            raw_centroid = struct.get("centroid_template")
            if isinstance(raw_centroid, list) and raw_centroid and len(tmpls) >= 2:
                tmpls.append([[float(v) for v in frame] for frame in raw_centroid])
            if not tmpls:
                continue
            art_seqs = [
                [str(tok) for tok in s]
                for s in (struct.get("articulatory_sequences") or [])
                if isinstance(s, list) and s
            ]
            out.append((node, word, tmpls, art_seqs))
        return out

    def recognize_speech_wav(
        self,
        workspace: Any,
        wav_bytes: bytes,
        *,
        tenant_id: str,
        scene_id: str = "default",
        max_dtw_distance: float = 0.64,
        min_margin: float = 0.012,
        continuous: bool = True,
        commit_unknowns: bool = True,
        use_native: bool = True,
        lang: str = "en",
        speaker_id: str = "",
        noise_suppress: bool | str = "auto",
    ) -> NativeSpeechRecognitionResult:
        """Decode isolated or continuous speech via Rust DTW + articulatory priors without LLMs."""
        if not tenant_id:
            raise ValueError("tenant_id must be non-empty")
        if not wav_bytes:
            return NativeSpeechRecognitionResult((), (), (), (), ())

        suppress_flag = noise_suppress is True
        frames = extract_speech_frames(
            wav_bytes, use_native=use_native, noise_suppress=suppress_flag
        )
        if noise_suppress == "auto" and len(frames) >= 8:
            rms_vals = sorted(f.rms for f in frames)
            peak_r = rms_vals[-1]
            q15_r = rms_vals[max(0, min(len(rms_vals) - 1, int(0.15 * len(rms_vals))))]
            if peak_r > 1e-5 and q15_r > 0.04 * peak_r:
                frames = extract_speech_frames(
                    wav_bytes, use_native=use_native, noise_suppress=True
                )
        protos = _prototypes_from_workspace(workspace, tenant_id=tenant_id)
        global_art = classify_articulatory_sequence(frames, protos)
        segments = _active_frame_bounds(frames)
        concepts = self._collect_word_concepts(workspace, tenant_id=tenant_id)

        audio_hash = hashlib.sha256(wav_bytes).hexdigest()
        obs_id = f"aud_obs_{scene_id}_{audio_hash[:12]}"
        scope = Scope(tenant_id=tenant_id)
        prov = Provenance(
            created_by="native_speech_grounding",
            source_node="native_speech_grounding",
        )

        hits: list[RecognizedWordHit] = []
        spans: list[SpeechSpan] = []
        unknowns: list[UnknownAcousticStructure] = []
        ops: list[TransactionOperation] = []

        max_tmpl_len = max(
            (len(t) for _, _, tmpls, _ in concepts for t in tmpls),
            default=40,
        )
        min_tmpl_len = min(
            (len(t) for _, _, tmpls, _ in concepts for t in tmpls),
            default=30,
        )
        sub_thresh = min(0.45, max_dtw_distance)

        for seg_idx, (seg_st, seg_en) in enumerate(segments):
            seg_frames = frames[seg_st : seg_en + 1]
            seg_vecs = [list(f.mfcc_cmvn) for f in seg_frames]
            seg_art = classify_articulatory_sequence(seg_frames, protos)
            seg_art_steady = classify_articulatory_sequence(seg_frames, protos, min_run_frames=2)
            seg_start_s = frames[seg_st].t_s
            seg_end_s = frames[seg_en].t_s + 0.025

            seg_hits: list[RecognizedWordHit] = []

            if concepts:
                is_single_word_len = len(seg_vecs) <= int(
                    max(1.48 * max_tmpl_len, max_tmpl_len + 24)
                )
                is_multiword_len = len(seg_vecs) >= max(24, int(1.55 * min_tmpl_len))

                # 1. Whole-segment match with multi-prototype consensus & rate-adaptive Sakoe-Chiba band
                if is_single_word_len:
                    scored_whole: list[tuple[float, float, float, AcousticConceptNode, str]] = []
                    for cnode, word, tmpls, art_seqs in concepts:
                        dists = sorted(
                            dtw_speech_distance(
                                seg_vecs,
                                tmpl,
                                band_ratio=min(
                                    0.55,
                                    max(
                                        0.35,
                                        abs(1.0 - float(len(seg_vecs)) / float(max(1, len(tmpl))))
                                        + 0.22,
                                    ),
                                ),
                                use_native=use_native,
                            )
                            for tmpl in tmpls
                        )
                        best_dtw = dists[0]
                        cons_dtw = 0.5 * (dists[0] + dists[1]) if len(dists) >= 2 else best_dtw
                        art_candidates = [
                            max(
                                articulatory_edit_similarity(seg_art, a),
                                articulatory_edit_similarity(seg_art_steady, a),
                            )
                            for a in art_seqs
                        ]
                        text_art = text_to_articulatory_sequence(word)
                        if text_art:
                            art_candidates.append(
                                max(
                                    articulatory_edit_similarity(seg_art, text_art),
                                    articulatory_edit_similarity(seg_art_steady, text_art),
                                )
                            )
                        best_art = max(art_candidates) if art_candidates else 0.5
                        score = 0.62 * best_dtw + 0.18 * cons_dtw + 0.20 * (1.0 - best_art)
                        scored_whole.append((score, best_dtw, best_art, cnode, word))
                    scored_whole.sort(key=lambda item: item[0])

                    top_score, top_dtw, top_art, top_node, top_word = scored_whole[0]
                    second_score = scored_whole[1][0] if len(scored_whole) > 1 else top_score + 0.5
                    margin_ok = (
                        (len(scored_whole) == 1)
                        or ((second_score - top_score) >= min_margin)
                        or (top_dtw <= max_dtw_distance * 0.72)
                    )
                    if (
                        top_score <= max_dtw_distance
                        and top_dtw <= max_dtw_distance + 0.05
                        and margin_ok
                    ):
                        conf = max(0.55, min(0.98, 1.0 - 0.85 * top_dtw + 0.12 * top_art))
                        seg_hits.append(
                            RecognizedWordHit(
                                word=top_word,
                                concept_id=top_node.id,
                                start_s=seg_start_s,
                                end_s=seg_end_s,
                                dtw_distance=float(top_dtw),
                                articulatory_similarity=float(top_art),
                                confidence=float(conf),
                            )
                        )

                # 2. Continuous multi-word subsequence spotting on longer utterances
                if continuous and is_multiword_len and len(seg_vecs) >= 16:
                    sub_cands: list[
                        tuple[float, int, int, float, float, AcousticConceptNode, str]
                    ] = []
                    for cnode, word, tmpls, art_seqs in concepts:
                        for tmpl in tmpls:
                            if len(tmpl) < 4:
                                continue
                            dist, rel_st, rel_en = subsequence_dtw_best_match(
                                seg_vecs, tmpl, use_native=use_native
                            )
                            if dist <= sub_thresh:
                                win_art = classify_articulatory_sequence(
                                    seg_frames[rel_st : rel_en + 1], protos
                                )
                                art_cands = [
                                    articulatory_edit_similarity(win_art, a) for a in art_seqs
                                ]
                                text_art = text_to_articulatory_sequence(word)
                                if text_art:
                                    art_cands.append(
                                        articulatory_edit_similarity(win_art, text_art)
                                    )
                                best_art = max(art_cands) if art_cands else 0.5
                                comb = 0.85 * dist + 0.15 * (1.0 - best_art)
                                sub_cands.append(
                                    (comb, rel_st, rel_en, dist, best_art, cnode, word)
                                )

                    sub_cands.sort(key=lambda item: item[0])
                    chosen: list[tuple[int, int, RecognizedWordHit]] = []
                    for _, rel_st, rel_en, dist, art_sim, cnode, word in sub_cands:
                        overlapped = False
                        for c_st, c_en, _ in chosen:
                            inter = max(0, min(rel_en, c_en) - max(rel_st, c_st) + 1)
                            min_len = max(1, min(rel_en - rel_st + 1, c_en - c_st + 1))
                            if inter / min_len > 0.40:
                                overlapped = True
                                break
                        if overlapped:
                            continue
                        w_start = seg_frames[rel_st].t_s
                        w_end = seg_frames[rel_en].t_s + 0.025
                        conf = max(0.50, min(0.96, 1.0 - 0.9 * dist + 0.1 * art_sim))
                        chosen.append(
                            (
                                rel_st,
                                rel_en,
                                RecognizedWordHit(
                                    word=word,
                                    concept_id=cnode.id,
                                    start_s=float(w_start),
                                    end_s=float(w_end),
                                    dtw_distance=float(dist),
                                    articulatory_similarity=float(art_sim),
                                    confidence=float(conf),
                                ),
                            )
                        )
                    chosen.sort(key=lambda item: item[0])
                    if (not seg_hits) or len(chosen) >= 2:
                        seg_hits = [item[2] for item in chosen]

            if seg_hits:
                hits.extend(seg_hits)
                phrase = " ".join(h.word.replace("_", " ") for h in seg_hits)
                mean_conf = sum(h.confidence for h in seg_hits) / len(seg_hits)
                spans.append(
                    SpeechSpan(
                        text=phrase,
                        start_s=float(seg_start_s),
                        end_s=float(seg_end_s),
                        confidence=round(mean_conf, 4),
                        lang=lang,
                        speaker_id=speaker_id,
                    )
                )
            else:
                reason = "no_learned_spoken_words" if not concepts else "unheard_spoken_word_ood"
                struct_id = f"unk_spk_{scene_id}_{audio_hash[:8]}_{seg_idx}"
                unk = UnknownAcousticStructure(
                    observation_id=obs_id,
                    structure_id=struct_id,
                    acoustic_signature={
                        "duration_s": float(seg_end_s - seg_start_s),
                        "frame_count": float(len(seg_frames)),
                    },
                    temporal_signature={
                        "start_s": float(seg_start_s),
                        "end_s": float(seg_end_s),
                    },
                    reconstruction_error=0.0,
                    membership_uncertainty=0.95,
                    novelty_score=0.92,
                    candidate_matches=tuple(c[0].id for c in concepts[:3]),
                    evidence_refs=(obs_id,),
                    discovery_reason=reason,
                )
                unknowns.append(unk)
                if commit_unknowns:
                    hyp = HypothesisNode(
                        id=struct_id,
                        scope=scope,
                        provenance=prov,
                        lifecycle=NodeLifecycle.OBSERVED,
                        statement=f"Unknown spoken word segment in {scene_id} ({reason})",
                        confidence=0.15,
                        properties={
                            "kind": "unknown_spoken_word",
                            "scene_id": scene_id,
                            "observation_id": obs_id,
                            "start_s": float(seg_start_s),
                            "end_s": float(seg_end_s),
                            "articulatory_sequence": list(seg_art),
                            "speech_template": _downsample_template(seg_vecs, max_frames=60),
                            "discovery_reason": reason,
                        },
                    )
                    ops.append(TransactionOperation(op=TransactionOp.UPSERT_NODE, node=hyp))
                    ops.append(
                        TransactionOperation(
                            op=TransactionOp.ADD_EDGE,
                            edge=HCIREdge(
                                id=f"e_unkspk_{uuid.uuid4().hex[:10]}",
                                edge_type=HCIREdgeType.IDENTIFIES,
                                sources=[obs_id],
                                targets=[struct_id],
                                provenance=prov,
                            ),
                        )
                    )

        if ops and commit_unknowns and workspace is not None:
            if workspace.graph.get_node(obs_id) is None:
                obs_node = AudioObservationNode(
                    id=obs_id,
                    scope=scope,
                    provenance=prov,
                    lifecycle=NodeLifecycle.OBSERVED,
                    audio_hash=audio_hash,
                    label=f"Native speech observation ({scene_id})",
                    event_type="speech",
                    properties={"scene_id": scene_id},
                )
                ops.insert(0, TransactionOperation(op=TransactionOp.UPSERT_NODE, node=obs_node))
            workspace.commit_operations(
                ops,
                author="native_speech_grounding",
                tenant_id=tenant_id,
            )

        return NativeSpeechRecognitionResult(
            spans=tuple(spans),
            hits=tuple(hits),
            articulatory_sequence=global_art,
            unknown_structures=tuple(unknowns),
            operations=tuple(ops),
        )

    def synthesize_speech_wav(
        self,
        text_or_tokens: str | Sequence[str],
        *,
        sample_rate: int = 16000,
        f0_hz: float = 135.0,
        phone_duration_s: float = 0.075,
        use_native: bool = True,
    ) -> bytes:
        """Synthesize spoken WAV directly from text or Layer-1 articulatory tokens."""
        if isinstance(text_or_tokens, str):
            return synthesize_text_speech(
                text_or_tokens,
                sample_rate=sample_rate,
                f0_hz=f0_hz,
                phone_duration_s=phone_duration_s,
                use_native=use_native,
            )
        return synthesize_articulatory_speech(
            text_or_tokens,
            sample_rate=sample_rate,
            f0_hz=f0_hz,
            phone_duration_s=phone_duration_s,
            use_native=use_native,
        )

    def verify_speech_analysis_by_synthesis(
        self,
        wav_bytes: bytes,
        workspace: Any | None = None,
        *,
        tenant_id: str = "default",
        f0_hz: float = 135.0,
        use_native: bool = True,
    ) -> SpeechSynthesisVerificationResult:
        """Closed-loop analysis-by-synthesis verification for native speech."""
        src_frames = extract_speech_frames(wav_bytes, use_native=use_native)
        protos = _prototypes_from_workspace(workspace, tenant_id=tenant_id)
        src_art = classify_articulatory_sequence(
            src_frames, protos, include_silence=False, min_run_frames=3
        )
        tokens = src_art or ("vowel_open",)
        synth_wav = synthesize_articulatory_speech(
            tokens, sample_rate=16000, f0_hz=f0_hz, phone_duration_s=0.075, use_native=use_native
        )
        res_frames = extract_speech_frames(synth_wav, use_native=use_native)
        res_art = classify_articulatory_sequence(
            res_frames, protos, include_silence=False, min_run_frames=3
        )
        art_sim = articulatory_edit_similarity(src_art, res_art)
        dtw = dtw_speech_distance(
            [f.mfcc_cmvn for f in src_frames],
            [f.mfcc_cmvn for f in res_frames],
            band_ratio=0.35,
            use_native=use_native,
        )
        return SpeechSynthesisVerificationResult(
            source_articulatory=src_art,
            resynthesized_articulatory=res_art,
            articulatory_similarity=float(art_sim),
            dtw_distance=float(dtw),
            synthesized_wav_bytes=synth_wav,
            passed=bool(len(res_frames) >= 6 and art_sim >= 0.45 and dtw <= 0.78),
        )


_SYNTH_FORMANT_TABLE: dict[
    str,
    tuple[
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        bool,
        bool,
    ],
] = {
    "silence": (
        300.0,
        100.0,
        0.0,
        1200.0,
        200.0,
        0.0,
        2500.0,
        300.0,
        0.0,
        0.0,
        0.0,
        0.70,
        False,
        True,
    ),
    "vowel_open": (
        730.0,
        90.0,
        1.0,
        1090.0,
        110.0,
        0.72,
        2440.0,
        150.0,
        0.25,
        1.0,
        0.0,
        1.25,
        False,
        False,
    ),
    "vowel_front": (
        340.0,
        70.0,
        0.85,
        2150.0,
        120.0,
        0.85,
        2950.0,
        160.0,
        0.35,
        1.0,
        0.0,
        1.15,
        False,
        False,
    ),
    "vowel_back": (
        380.0,
        75.0,
        1.0,
        780.0,
        95.0,
        0.65,
        2300.0,
        150.0,
        0.15,
        1.0,
        0.0,
        1.15,
        False,
        False,
    ),
    "nasal": (
        280.0,
        65.0,
        1.0,
        1050.0,
        160.0,
        0.22,
        2200.0,
        220.0,
        0.08,
        0.72,
        0.0,
        0.95,
        False,
        False,
    ),
    "fricative_sibilant": (
        1800.0,
        400.0,
        0.10,
        3900.0,
        700.0,
        0.90,
        5400.0,
        900.0,
        1.0,
        0.0,
        0.90,
        1.0,
        False,
        False,
    ),
    "fricative_soft": (
        1200.0,
        350.0,
        0.25,
        2200.0,
        600.0,
        0.65,
        3600.0,
        800.0,
        0.55,
        0.0,
        0.65,
        0.90,
        False,
        False,
    ),
    "plosive_burst": (
        600.0,
        220.0,
        0.35,
        1650.0,
        420.0,
        0.75,
        3100.0,
        650.0,
        0.60,
        0.25,
        0.95,
        0.65,
        True,
        False,
    ),
    "liquid_glide": (
        450.0,
        85.0,
        0.90,
        1450.0,
        130.0,
        0.70,
        2450.0,
        170.0,
        0.28,
        0.85,
        0.05,
        0.85,
        False,
        False,
    ),
}


def _synthesize_articulatory_speech_python(
    tokens: Sequence[str],
    *,
    sample_rate: int = 16000,
    f0_hz: float = 135.0,
    phone_duration_s: float = 0.075,
) -> bytes:
    """Pure-Python formant/articulatory synthesizer matching ``rust/perception/src/speech_synth.rs``."""
    if not tokens:
        raise ValueError("articulatory token list must be non-empty")
    if sample_rate < 8000:
        raise ValueError(f"sample_rate must be >= 8000 Hz, got {sample_rate}")
    if not math.isfinite(f0_hz) or not (50.0 <= f0_hz <= 500.0):
        raise ValueError(f"f0_hz must be in [50, 500], got {f0_hz}")
    if not math.isfinite(phone_duration_s) or not (0.02 <= phone_duration_s <= 0.40):
        raise ValueError(f"phone_duration_s must be in [0.02, 0.40], got {phone_duration_s}")

    from scipy.signal import lfilter  # type: ignore[import-untyped]

    sr = float(sample_rate)
    fade_samples = max(4, int(0.008 * sr))
    chunks: list[np.ndarray] = []
    phase = 0.0
    prng = 0x9E3779B97F4A7C15
    prev_noise = 0.0
    mask64 = 0xFFFFFFFFFFFFFFFF

    def _bpf_coeffs(center: float, bw: float) -> tuple[np.ndarray, np.ndarray]:
        fc = max(80.0, min(sr * 0.45, center))
        q = max(0.5, min(25.0, fc / max(40.0, bw)))
        w0 = 2.0 * math.pi * fc / sr
        alpha = math.sin(w0) / (2.0 * q)
        cos_w0 = math.cos(w0)
        a0 = 1.0 + alpha
        b = np.asarray([alpha / a0, 0.0, -alpha / a0], dtype=np.float64)
        a = np.asarray([1.0, (-2.0 * cos_w0) / a0, (1.0 - alpha) / a0], dtype=np.float64)
        return b, a

    total_p = len(tokens)
    for idx, tok in enumerate(tokens):
        key = tok.strip().lower()
        params = _SYNTH_FORMANT_TABLE.get(key, _SYNTH_FORMANT_TABLE["liquid_glide"])
        f1, bw1, g1, f2, bw2, g2, f3, bw3, g3, vg, ng, dscale, is_plos, is_sil = params
        n_samp = max(fade_samples * 2, int(round(phone_duration_s * dscale * sr)))
        if is_sil:
            chunks.append(np.zeros(n_samp, dtype=np.float32))
            continue

        s_idx = np.arange(n_samp, dtype=np.float64)
        if is_plos:
            u = s_idx / float(n_samp)
            env = np.where(u < 0.35, 0.04, np.exp(-4.0 * (u - 0.35) / 0.65))
        else:
            r_in = np.where(
                s_idx < fade_samples,
                0.5 * (1.0 - np.cos(math.pi * s_idx / float(fade_samples))),
                1.0,
            )
            rem = (n_samp - 1) - s_idx
            r_out = np.where(
                rem < fade_samples,
                0.5 * (1.0 - np.cos(math.pi * rem / float(fade_samples))),
                1.0,
            )
            env = r_in * r_out

        decline = 1.0 - 0.12 * (float(idx) / float(max(1, total_p)))
        eff_f0 = f0_hz * decline
        phases = (phase + np.arange(1, n_samp + 1, dtype=np.float64) * (eff_f0 / sr)) % 1.0
        phase = float(phases[-1]) if n_samp > 0 else phase
        glottal = 0.55 * np.sin(2.0 * math.pi * phases) + 0.45 * (2.0 * phases - 1.0)

        noise = np.empty(n_samp, dtype=np.float64)
        for k in range(n_samp):
            prng = (prng * 6364136223846793005 + 1442695040888963407) & mask64
            white = float(prng >> 33) / 1073741823.5 - 1.0
            noise[k] = white - 0.65 * prev_noise
            prev_noise = white

        exc = vg * glottal + ng * noise
        b1, a1 = _bpf_coeffs(f1, bw1)
        b2, a2 = _bpf_coeffs(f2, bw2)
        b3, a3 = _bpf_coeffs(f3, bw3)
        f_out = g1 * lfilter(b1, a1, exc) + g2 * lfilter(b2, a2, exc) + g3 * lfilter(b3, a3, exc)
        chunks.append((env * f_out).astype(np.float32))

    samples = np.concatenate(chunks)
    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    if peak > 1e-6:
        samples = np.clip(samples * (0.85 / peak), -1.0, 1.0)

    pcm16 = np.round(samples * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def synthesize_articulatory_speech(
    tokens: Sequence[str],
    *,
    sample_rate: int = 16000,
    f0_hz: float = 135.0,
    phone_duration_s: float = 0.075,
    use_native: bool = True,
) -> bytes:
    """Synthesize PCM16 WAV bytes from Layer-1 universal articulatory manner tokens."""
    tok_list = [str(t) for t in tokens]
    if use_native:
        try:
            import hbllm_perception_rs  # type: ignore[import-not-found]

            return bytes(
                hbllm_perception_rs.synthesize_articulatory_speech(
                    tok_list,
                    sample_rate=int(sample_rate),
                    f0_hz=float(f0_hz),
                    phone_duration_s=float(phone_duration_s),
                )
            )
        except ImportError:
            pass
    return _synthesize_articulatory_speech_python(
        tok_list, sample_rate=sample_rate, f0_hz=f0_hz, phone_duration_s=phone_duration_s
    )


def synthesize_text_speech(
    text: str,
    *,
    sample_rate: int = 16000,
    f0_hz: float = 135.0,
    phone_duration_s: float = 0.075,
    use_native: bool = True,
) -> bytes:
    """Synthesize PCM16 WAV bytes directly from text via universal articulatory tokens."""
    if use_native:
        try:
            import hbllm_perception_rs  # type: ignore[import-not-found]

            return bytes(
                hbllm_perception_rs.synthesize_text_speech(
                    text,
                    sample_rate=int(sample_rate),
                    f0_hz=float(f0_hz),
                    phone_duration_s=float(phone_duration_s),
                )
            )
        except ImportError:
            pass
    tokens: list[str] = []
    for raw_word in text.split():
        w_toks = list(text_to_articulatory_sequence(raw_word))
        if not w_toks:
            continue
        if tokens:
            tokens.append("silence")
        tokens.extend(w_toks)
    if not tokens:
        raise ValueError("text contains no pronounceable alphabetic tokens")
    return _synthesize_articulatory_speech_python(
        tokens, sample_rate=sample_rate, f0_hz=f0_hz, phone_duration_s=phone_duration_s
    )


# MM-020: Honest boundary — formant synthesizer generates articulatory manner approximations,
# NOT full prosodic/natural-language speech synthesis.
FULL_LANGUAGE_SYNTHESIS: bool = False
SYNTHESIS_CAPABILITY_SCOPE: str = "articulatory_formant_prototype"

__all__ = [
    "FULL_LANGUAGE_SYNTHESIS",
    "NativeSpeechGroundingEngine",
    "NativeSpeechRecognitionResult",
    "RecognizedWordHit",
    "SYNTHESIS_CAPABILITY_SCOPE",
    "SpeechFrameDescriptor",
    "SpeechSynthesisVerificationResult",
    "articulatory_edit_similarity",
    "classify_articulatory_sequence",
    "dtw_speech_distance",
    "extract_speech_frames",
    "subsequence_dtw_best_match",
    "synthesize_articulatory_speech",
    "synthesize_text_speech",
    "text_to_articulatory_sequence",
]
