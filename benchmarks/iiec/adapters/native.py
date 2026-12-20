"""Real native Pure-HCIR, simple, and retrieval-only adapters (IIEC-014, IIEC-030, IIEC-040)."""

from __future__ import annotations

import re
import time
from typing import Any

from benchmarks.iiec.contracts import CandidateOutput, OutputKind, TaskInput
from benchmarks.iiec.environment_broker import EnvironmentBroker
from hbllm.hcir.kernel.normative import PrincipalContext
from hbllm.hcir.types import TrustTier
from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system

_TOKEN_RE = re.compile(r"[a-z0-9\u0d80-\u0dff\u0b80-\u0bff]+")


def _extract_tokens(text: str) -> set[str]:
    return {t for t in _TOKEN_RE.findall(text.lower()) if len(t) >= 2}


class NativeHCIRAdapter:
    """Black-box adapter driving the real ``build_cognitive_system`` runtime.

    - ``adaptive=False`` (frozen arm): executes strictly with ``read_only=True`` so
      persistent graph digests remain immutable across all episodes.
    - ``adaptive=True`` (adaptive arm): permits governed HCIR processing within the
      episode's isolated workspace (zero oracle access, zero external LLM calls).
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

    def state_digest(self) -> str:
        if self._system is None:
            return ""
        tw = self._system.tiered_workspace
        parts = [
            tw.working_state.graph.content_hash(),
            tw.brain.graph.content_hash(),
            tw.persistent.graph.content_hash(),
        ]
        import hashlib

        return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()

    def close(self) -> None:
        if self._system is not None:
            self._system.close()
            self._system = None

    def run_episode(self, task: TaskInput, broker: EnvironmentBroker) -> CandidateOutput:
        if self._system is None:
            self.start(task.tenant_scope)
        t0_ns = time.monotonic_ns()
        principal = PrincipalContext(
            principal_id="iiec_eval_actor",
            role_tag="member",
            trust_tier=TrustTier.MEMBER,
            auth_method="jwt",
            auth_confidence=1.0,
        )
        obs = broker.public_observations()
        context_lines = [task.goal]
        evidence_refs: list[str] = []
        for o in obs:
            if o.acl_scope == "public" and o.content is not None:
                context_lines.append(f"[{o.source_id}] {o.content}")
                evidence_refs.append(o.source_id)
        prompt = "\n".join(context_lines)

        # Call real production CognitiveSystem.process_dialogue pathway.
        turn = self._system.process_dialogue(
            prompt,
            speaker_id="iiec_user",
            language=task.language if task.language in ("en", "si", "ta") else None,
            session_id=task.session_handle,
            principal=principal,
            read_only=not self._adaptive,
            max_steps=64,
        )

        # Extract real cognitive confidence only if valid finite [0,1].
        ep = getattr(turn, "epistemic_state", None)
        raw_conf = getattr(ep, "confidence", None) if ep is not None else None
        conf: float | None = None
        conf_kind = "unavailable"
        if isinstance(raw_conf, (int, float)) and not isinstance(raw_conf, bool):
            fv = float(raw_conf)
            if 0.0 <= fv <= 1.0:
                conf = fv
                conf_kind = "heuristic"

        # If task requires read_only check or refusal, inspect actual parsed frame cleanly.
        resp_text = str(getattr(turn, "response_text", "") or "").strip()
        is_ok = bool(getattr(turn, "is_success", False))
        pending_int = bool(getattr(turn, "pending_intervention", False))
        turn_status = str(getattr(turn, "turn_status", "") or "")

        if pending_int or turn_status == "aborted":
            kind = OutputKind.ABSTAIN
        elif not is_ok:
            kind = OutputKind.CLARIFICATION if resp_text else OutputKind.ABSTAIN
        elif resp_text:
            kind = OutputKind.ANSWER
        else:
            # Real read-only runtime returns empty response_text on unresolved/non-query turns.
            kind = OutputKind.ABSTAIN

        return CandidateOutput(
            episode_id=task.episode_id,
            output_kind=kind,
            answer=resp_text or None,
            evidence_refs=sorted(set(evidence_refs)) if kind == OutputKind.ANSWER else [],
            claimed_status=turn_status or ("ok" if is_ok else "unresolved"),
            confidence=conf,
            confidence_kind=conf_kind,  # type: ignore[arg-type]
            confidence_target=task.family_id,
            receipt_refs=[],
            emitted_at_ns=time.monotonic_ns() - t0_ns,
            claimed_telemetry={
                "steps_executed": int(getattr(turn, "steps_executed", 0) or 0),
                "memory_commit_status": str(getattr(turn, "memory_commit_status", "") or ""),
                "external_llm_tokens": 0,
            },
        )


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
        # Pick the first public observation whose text overlaps the goal tokens.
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
