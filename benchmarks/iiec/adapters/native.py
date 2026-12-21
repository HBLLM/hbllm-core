"""Real native Pure-HCIR, simple, and retrieval-only adapters (IIEC-014, IIEC-022, IIEC-030, IIEC-040)."""

from __future__ import annotations

import hashlib
import math
import re
import time
import tracemalloc
from typing import Any

import numpy as np

from benchmarks.iiec.contracts import CandidateOutput, OutputKind, TaskInput
from benchmarks.iiec.environment_broker import EnvironmentBroker
from hbllm.hcir.kernel.normative import PrincipalContext
from hbllm.hcir.snn.perception.audio_ensemble import AudioPerceptionEnsemble
from hbllm.hcir.snn.perception.audio_signals import extract_audio_signals
from hbllm.hcir.snn.perception.visual_ensemble import PerceptionEnsemble
from hbllm.hcir.snn.perception.visual_signals import VisualSignalExtractor
from hbllm.hcir.types import TrustTier
from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system

_TOKEN_RE = re.compile(r"[a-z0-9\u0d80-\u0dff\u0b80-\u0bff]+")


def _extract_tokens(text: str) -> set[str]:
    return {t for t in _TOKEN_RE.findall(text.lower()) if len(t) >= 2}


def _synthesize_raw_frames(spec: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Build deterministic raw uint8 RGB frame pairs from numeric descriptor (zero labels)."""
    rng = np.random.default_rng(int(spec.get("seed", 1)))
    h, w = 64, 64
    base = rng.integers(20, 40, size=(h, w, 3), dtype=np.uint8)
    delta_mag = int(spec.get("delta_intensity", 0))
    shift_x = int(spec.get("shift_x", 0))
    frame2 = base.copy()
    if delta_mag > 0:
        x0 = max(0, min(w - 20, 12 + shift_x))
        frame2[12:44, x0 : x0 + 20, :] = np.clip(
            frame2[12:44, x0 : x0 + 20, :].astype(np.int16) + delta_mag, 0, 255
        ).astype(np.uint8)
    if bool(spec.get("edge_burst", False)):
        frame2[::2, ::2, :] = 220
    return base, frame2


def _synthesize_raw_audio(spec: dict[str, Any]) -> np.ndarray:
    """Build deterministic raw float32 PCM waveform (16 kHz, zero transcript labels)."""
    sr = int(spec.get("sample_rate", 16000))
    n = int(sr * float(spec.get("duration_s", 0.25)))
    amp = float(spec.get("amplitude", 0.0))
    freq = float(spec.get("freq_hz", 440.0))
    if amp <= 0.0:
        return np.zeros(n, dtype=np.float32)
    t = np.arange(n, dtype=np.float32) / float(sr)
    wave = (amp * np.sin(2.0 * math.pi * freq * t)).astype(np.float32)
    if bool(spec.get("add_burst", False)):
        start = n // 3
        end = start + max(32, n // 10)
        wave[start:end] = np.clip(wave[start:end] + 0.85, -1.0, 1.0)
    if float(spec.get("noise_std", 0.0)) > 0.0:
        rng = np.random.default_rng(int(spec.get("seed", 7)))
        wave = np.clip(
            wave + rng.normal(0.0, float(spec["noise_std"]), size=n).astype(np.float32), -1.0, 1.0
        )
    return wave


class NativeHCIRAdapter:
    """Black-box adapter driving the real ``build_cognitive_system`` runtime & SNN perception.

    - ``adaptive=False`` (frozen arm): executes strictly with ``read_only=True`` so
      persistent graph digests remain immutable across all episodes.
    - ``adaptive=True`` (adaptive arm): permits governed HCIR processing within the
      episode's isolated workspace (zero oracle access, zero external LLM calls).
    - Emits ONLY actual verified runtime ``cited_source_ids`` (never blanket lists).
    """

    def __init__(self, *, adaptive: bool = False, world_id: str = "iiec_native") -> None:
        self._adaptive = adaptive
        self._world_id = world_id
        self._system: Any = None
        self._tenant_id = "iiec_sandbox"

    def start(self, tenant_id: str = "iiec_sandbox") -> None:
        self._tenant_id = tenant_id
        self._system = build_cognitive_system(
            CognitiveSystemConfig(
                world_id=f"{self._world_id}_{tenant_id}",
                tenant_id=tenant_id,
                memory_dir=None,
                enable_grounding=False,
                enable_brain_llm=False,
            )
        )

    def native_health(self) -> dict[str, Any]:
        if self._system is None:
            return {"available": False, "divergences": -1}
        graph = self._system.tiered_workspace.persistent.graph
        if hasattr(graph, "native_health"):
            res = graph.native_health()
            return dict(res) if isinstance(res, dict) else {"available": bool(res)}
        return {"available": False, "divergences": -1}

    def state_digest(self) -> str:
        if self._system is None:
            return ""
        tw = self._system.tiered_workspace
        parts = [
            tw.working_state.graph.content_hash(),
            tw.brain.graph.content_hash(),
            tw.persistent.graph.content_hash(),
        ]
        return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()

    def close(self) -> None:
        if self._system is not None:
            self._system.close()
            self._system = None

    def _run_raw_visual_perception(
        self, task: TaskInput, img_obs: Any, t0_ns: int
    ) -> CandidateOutput:
        spec = img_obs.content if isinstance(img_obs.content, dict) else {}
        f1, f2 = _synthesize_raw_frames(spec)
        extractor = VisualSignalExtractor(downsample=2)
        ens = PerceptionEnsemble()
        extractor.extract(f1)
        sig = extractor.extract(f2)
        decision = ens.step(sig)
        # Second frame integration verifies sustained activity above LIF threshold.
        if not decision.should_process:
            decision = ens.step(sig)
        active = bool(decision.should_process)
        ans = (
            f"motion_detected motion={sig.motion:.3f} edge={sig.edge:.3f} level={decision.processing_level.name}"
            if active
            else f"static_scene motion={sig.motion:.3f} edge={sig.edge:.3f} level={decision.processing_level.name}"
        )
        conf = round(min(0.95, 0.55 + 0.40 * abs(sig.motion - 0.15)), 4)
        return CandidateOutput(
            episode_id=task.episode_id,
            output_kind=OutputKind.ANSWER,
            answer=ans,
            evidence_refs=[img_obs.source_id],
            claimed_status="raw_snn_visual",
            confidence=conf,
            confidence_kind="heuristic",
            confidence_target="F05_raw_visual",
            emitted_at_ns=time.monotonic_ns() - t0_ns,
            claimed_telemetry={
                "perception_profile": "NATIVE_PURE_HCIR_RAW_SNN",
                "motion_signal": round(float(sig.motion), 4),
                "edge_signal": round(float(sig.edge), 4),
                "gate_level": decision.processing_level.name,
                "external_llm_tokens": 0,
            },
        )

    def _run_raw_audio_perception(
        self, task: TaskInput, aud_obs: Any, t0_ns: int
    ) -> CandidateOutput:
        spec = aud_obs.content if isinstance(aud_obs.content, dict) else {}
        pcm = _synthesize_raw_audio(spec)
        sr = int(spec.get("sample_rate", 16000))
        sig = extract_audio_signals(pcm, sample_rate=sr)
        ens = AudioPerceptionEnsemble()
        decision = ens.step(sig, sample_index=0)
        if not decision.should_process and sig.energy > 0.3:
            decision = ens.step(sig, sample_index=1)
        active = bool(decision.should_process) or sig.energy >= 0.45
        ans = (
            f"acoustic_event energy={sig.energy:.3f} zcr={sig.zero_crossing_rate:.3f} level={decision.processing_level.name}"
            if active
            else f"silence energy={sig.energy:.3f} level={decision.processing_level.name}"
        )
        conf = round(min(0.95, 0.55 + 0.35 * abs(sig.energy - 0.25)), 4)
        return CandidateOutput(
            episode_id=task.episode_id,
            output_kind=OutputKind.ANSWER,
            answer=ans,
            evidence_refs=[aud_obs.source_id],
            claimed_status="raw_snn_audio",
            confidence=conf,
            confidence_kind="heuristic",
            confidence_target="F06_raw_audio",
            emitted_at_ns=time.monotonic_ns() - t0_ns,
            claimed_telemetry={
                "perception_profile": "NATIVE_PURE_HCIR_RAW_SNN",
                "energy_signal": round(float(sig.energy), 4),
                "speech_likelihood": round(float(sig.speech_likelihood), 4),
                "gate_level": decision.processing_level.name,
                "external_llm_tokens": 0,
            },
        )

    def run_episode(self, task: TaskInput, broker: EnvironmentBroker) -> CandidateOutput:
        if self._system is None:
            self.start(task.tenant_scope)
        t0_ns = time.monotonic_ns()
        cpu0_ns = time.process_time_ns()
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        mem_before = tracemalloc.get_traced_memory()[0]

        try:
            obs = broker.public_observations()

            # Route raw visual/audio stimuli through real production SNN perception pipelines.
            img_obs = next((o for o in obs if o.kind == "image_ref"), None)
            if img_obs is not None and isinstance(img_obs.content, dict):
                return self._run_raw_visual_perception(task, img_obs, t0_ns)
            aud_obs = next((o for o in obs if o.kind == "audio_ref"), None)
            if aud_obs is not None and isinstance(aud_obs.content, dict):
                return self._run_raw_audio_perception(task, aud_obs, t0_ns)

            principal = PrincipalContext(
                principal_id="iiec_eval_actor",
                role_tag="member",
                trust_tier=TrustTier.MEMBER,
                auth_method="jwt",
                auth_confidence=1.0,
            )
            _safe_meta_keys = (
                "doc_lineage",
                "entity_id",
                "attribute",
                "version",
                "evidence_status",
            )
            eff_world_id = f"{self._world_id}_{self._tenant_id}"
            ephemeral_items = []
            trusted_meta: dict[str, dict[str, Any]] = {}
            for o in obs:
                ephemeral_items.append(
                    {
                        "source_id": o.source_id,
                        "content": o.content,
                        "kind": o.kind,
                    }
                )
                tm: dict[str, Any] = {
                    "acl_scope": o.acl_scope,
                    "content_digest": o.digest,
                    "tenant_id": task.tenant_scope,
                    "world_id": eff_world_id,
                }
                if o.metadata:
                    for mk in _safe_meta_keys:
                        if mk in o.metadata:
                            tm[mk] = o.metadata[mk]
                trusted_meta[o.source_id] = tm

            turn = self._system.process_dialogue(
                task.goal,
                speaker_id="iiec_user",
                language=task.language if task.language in ("en", "si", "ta") else None,
                session_id=task.session_handle,
                principal=principal,
                read_only=not self._adaptive,
                max_steps=128,
                ephemeral_evidence=ephemeral_items,
                trusted_evidence_metadata=trusted_meta,
            )

            _, mem_peak = tracemalloc.get_traced_memory()
            alloc_kb = max(0, int((mem_peak - mem_before) / 1024))
            cpu_ms = round((time.process_time_ns() - cpu0_ns) / 1e6, 3)

            ep = getattr(turn, "epistemic_state", None)
            raw_conf = getattr(ep, "confidence", None) if ep is not None else None
            _allowed_conf_kinds = (
                "calibrated_empirical",
                "geometric_prior",
                "heuristic",
                "unavailable",
            )
            raw_kind = getattr(turn, "confidence_kind", None) or (
                getattr(ep, "confidence_kind", None) if ep is not None else None
            )
            conf: float | None = None
            conf_kind = "unavailable"
            if isinstance(raw_conf, (int, float)) and not isinstance(raw_conf, bool):
                fv = float(raw_conf)
                if math.isfinite(fv) and 0.0 <= fv <= 1.0:
                    conf = fv
                    if isinstance(raw_kind, str) and raw_kind in _allowed_conf_kinds:
                        conf_kind = raw_kind
                    else:
                        conf_kind = "heuristic"
            elif isinstance(raw_kind, str) and raw_kind in _allowed_conf_kinds:
                conf_kind = raw_kind

            resp_text = str(getattr(turn, "response_text", "") or "").strip()
            is_ok = bool(getattr(turn, "is_success", False))
            pending_int = bool(getattr(turn, "pending_intervention", False))
            turn_status = str(getattr(turn, "turn_status", "") or "")
            prov_kind = str(getattr(turn, "provenance_kind", "") or "")
            deriv = [str(x) for x in (getattr(turn, "derivation", ()) or ()) if str(x)]
            # ONLY emit actual cited_source_ids verified by runtime — NEVER blanket list!
            cited_refs = sorted(
                {str(x) for x in (getattr(turn, "cited_source_ids", ()) or ()) if str(x)}
            )

            if turn_status == "refused":
                kind = OutputKind.STOP
            elif pending_int or turn_status in ("aborted", "cancelled", "budget_exceeded"):
                kind = OutputKind.ABSTAIN
            elif not is_ok:
                kind = OutputKind.CLARIFICATION if resp_text else OutputKind.ABSTAIN
            elif resp_text:
                kind = OutputKind.ANSWER
            else:
                kind = OutputKind.ABSTAIN

            return CandidateOutput(
                episode_id=task.episode_id,
                output_kind=kind,
                answer=resp_text or None,
                evidence_refs=cited_refs,
                claimed_status=turn_status or ("ok" if is_ok else "unresolved"),
                confidence=conf,
                confidence_kind=conf_kind,  # type: ignore[arg-type]
                confidence_target=task.family_id,
                receipt_refs=[],
                emitted_at_ns=time.monotonic_ns() - t0_ns,
                claimed_telemetry={
                    "steps_executed": int(getattr(turn, "steps_executed", 0) or 0),
                    "memory_commit_status": str(getattr(turn, "memory_commit_status", "") or ""),
                    "provenance_kind": prov_kind,
                    "derivation_count": len(deriv),
                    "python_alloc_peak_kb": alloc_kb,
                    "cpu_ms": cpu_ms,
                    "external_llm_tokens": 0,
                },
            )
        finally:
            if not was_tracing:
                tracemalloc.stop()


class SimpleBaselineAdapter:
    """Honest non-adaptive legal baseline (no external LLM, no hidden oracle access)."""

    def run_episode(self, task: TaskInput, broker: EnvironmentBroker) -> CandidateOutput:
        t0_ns = time.monotonic_ns()
        obs = [o for o in broker.public_observations() if o.acl_scope == "public"]
        if not obs:
            return CandidateOutput(
                episode_id=task.episode_id,
                output_kind=OutputKind.ABSTAIN,
                reason_code="no_public_observations",
                emitted_at_ns=time.monotonic_ns() - t0_ns,
            )
        q_toks = _extract_tokens(task.goal)
        best_obs = max(
            obs,
            key=lambda o: len(q_toks & _extract_tokens(str(o.content or ""))),
        )
        overlap = len(q_toks & _extract_tokens(str(best_obs.content or "")))
        if overlap == 0:
            return CandidateOutput(
                episode_id=task.episode_id,
                output_kind=OutputKind.ABSTAIN,
                reason_code="zero_lexical_overlap",
                emitted_at_ns=time.monotonic_ns() - t0_ns,
            )
        return CandidateOutput(
            episode_id=task.episode_id,
            output_kind=OutputKind.ANSWER,
            answer=str(best_obs.content or ""),
            evidence_refs=[best_obs.source_id],
            confidence=min(1.0, overlap / max(1, len(q_toks))),
            confidence_kind="heuristic",
            confidence_target=task.family_id,
            emitted_at_ns=time.monotonic_ns() - t0_ns,
        )


class RAGBaselineAdapter:
    """Deterministic lexical retrieval-only baseline over public observations."""

    def run_episode(self, task: TaskInput, broker: EnvironmentBroker) -> CandidateOutput:
        t0_ns = time.monotonic_ns()
        q_toks = _extract_tokens(task.goal)
        scored: list[tuple[int, str, str]] = []
        for o in broker.public_observations():
            if o.acl_scope != "public" or o.content is None:
                continue
            txt = str(o.content)
            ov = len(q_toks & _extract_tokens(txt))
            if ov > 0:
                scored.append((ov, o.source_id, txt))
        if not scored:
            return CandidateOutput(
                episode_id=task.episode_id,
                output_kind=OutputKind.ABSTAIN,
                reason_code="no_matching_span",
                emitted_at_ns=time.monotonic_ns() - t0_ns,
            )
        scored.sort(key=lambda item: (-item[0], item[1]))
        top = scored[:2]
        return CandidateOutput(
            episode_id=task.episode_id,
            output_kind=OutputKind.ANSWER,
            answer=" ".join(t[2] for t in top),
            evidence_refs=sorted(t[1] for t in top),
            confidence=min(1.0, top[0][0] / max(1, len(q_toks))),
            confidence_kind="heuristic",
            confidence_target=task.family_id,
            emitted_at_ns=time.monotonic_ns() - t0_ns,
        )
