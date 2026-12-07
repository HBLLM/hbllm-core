"""Governed Layer-0 multimodal correlation, open-world learning, dialogue & speech capabilities.

Exposes:
- ``multimodal.correlate_scene``: Commit ``CORRELATES_WITH`` edges across Vision, Motion, Audio, and Sensory percepts.
- ``multimodal.bind_book_knowledge``: Bind scene percepts & words to book ``ConceptNode``s and ``GroundedConceptNode``s.
- ``multimodal.verify_book_beliefs``: Verify book ``BeliefNode`` claims against live measurements.
- ``multimodal.learn_visual``: Learn a natural visual concept prototype from an image exemplar.
- ``multimodal.learn_speech``: Learn a speaker-normalized spoken-word prototype from PCM WAV audio.
- ``multimodal.dialogue``: Run LLM-free typed or spoken-WAV multimodal Q&A / assertion / command turns.
- ``multimodal.resolve_curiosity``: Resolve an unresolved novelty hypothesis via a supplied label.
- ``multimodal.synthesize_speech``: Synthesize PCM16 WAV speech directly via pure-Rust formant/articulatory ALUs.
"""

from __future__ import annotations

import base64
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from typing import Any

from hbllm.hcir.grounding.active_multimodal_learner import ActiveMultimodalLearner
from hbllm.hcir.grounding.audio.native_speech import (
    NativeSpeechGroundingEngine,
    synthesize_articulatory_speech,
    synthesize_text_speech,
)
from hbllm.hcir.grounding.knowledge_bridge import MultimodalKnowledgeBridge
from hbllm.hcir.grounding.multimodal_dialogue import MultimodalDialogueRuntime
from hbllm.hcir.grounding.scene.visual_concepts import VisualConceptGroundingEngine
from hbllm.hcir.grounding.sensory.cross_modal import CrossModalBindingEngine
from hbllm.hcir.workspace import HCIRWorkspaceState

MULTIMODAL_CAPABILITIES: tuple[str, ...] = (
    "multimodal.correlate_scene",
    "multimodal.bind_book_knowledge",
    "multimodal.verify_book_beliefs",
    "multimodal.learn_visual",
    "multimodal.learn_speech",
    "multimodal.dialogue",
    "multimodal.resolve_curiosity",
    "multimodal.synthesize_speech",
)


def _decode_bytes_arg(params: Mapping[str, Any], raw_key: str, b64_key: str) -> bytes:
    raw = params.get(raw_key)
    if isinstance(raw, (bytes, bytearray)):
        return bytes(raw)
    b64 = params.get(b64_key)
    if isinstance(b64, str) and b64.strip():
        return base64.b64decode(b64.strip())
    raise ValueError(f"Expected {raw_key!r} (bytes) or {b64_key!r} (base64 str)")


class MultimodalCapabilityExecutor:
    """Kernel-governed Layer-0 executor for ``multimodal.*`` syscalls."""

    def __init__(
        self,
        *,
        default_capability: str = "multimodal.correlate_scene",
        workspace: HCIRWorkspaceState | None = None,
        bridge: MultimodalKnowledgeBridge | None = None,
    ) -> None:
        self._default_capability = default_capability
        self._workspace = workspace
        self._bridge = bridge or MultimodalKnowledgeBridge()
        self._vis_engine = VisualConceptGroundingEngine()
        self._spk_engine = NativeSpeechGroundingEngine()
        self._active_learner = ActiveMultimodalLearner(
            visual_concepts=self._vis_engine,
            speech_engine=self._spk_engine,
            bridge=self._bridge,
        )

    @property
    def is_available(self) -> bool:
        return True

    async def execute(self, params: dict[str, Any]) -> dict[str, Any]:
        cap = str(params.get("capability") or self._default_capability)
        tenant_id = str(params.get("tenant_id") or "default").strip() or "default"
        scene_id = str(params.get("scene_id") or "default").strip() or "default"

        if cap == "multimodal.synthesize_speech":
            sr = int(params.get("sample_rate", 16000))
            f0_hz = float(params.get("f0_hz", 135.0))
            phone_dur = float(params.get("phone_duration_s", 0.075))
            use_native = bool(params.get("use_native", True))
            tokens = params.get("articulatory_tokens")
            if isinstance(tokens, Sequence) and not isinstance(tokens, str):
                wav_b = synthesize_articulatory_speech(
                    [str(t) for t in tokens],
                    sample_rate=sr,
                    f0_hz=f0_hz,
                    phone_duration_s=phone_dur,
                    use_native=use_native,
                )
            else:
                text = str(params.get("text") or "").strip()
                if not text:
                    raise ValueError(f"{cap} requires 'text' or 'articulatory_tokens'")
                wav_b = synthesize_text_speech(
                    text,
                    sample_rate=sr,
                    f0_hz=f0_hz,
                    phone_duration_s=phone_dur,
                    use_native=use_native,
                )
            return {
                "ok": True,
                "capability": cap,
                "tenant_id": tenant_id,
                "sample_rate": sr,
                "audio_wav_b64": base64.b64encode(wav_b).decode("ascii"),
                "wav_size_bytes": len(wav_b),
            }

        ws = params.get("workspace") or self._workspace
        if ws is None:
            raise ValueError(f"{cap} requires a workspace instance")

        if cap == "multimodal.correlate_scene":
            gap_s = float(params.get("max_temporal_gap_s", 2.0))
            max_edges = int(params.get("max_edges", 128))
            corrs = CrossModalBindingEngine(max_temporal_gap_s=gap_s).commit_correlations(
                ws,
                tenant_id=tenant_id,
                scene_id=scene_id,
                max_edges=max_edges,
            )
            return {
                "ok": True,
                "capability": cap,
                "tenant_id": tenant_id,
                "scene_id": scene_id,
                "correlations_count": len(corrs),
            }

        if cap == "multimodal.bind_book_knowledge":
            raw_labels = params.get("ostensive_labels")
            ostensive: dict[str, Sequence[str]] | None = None
            if isinstance(raw_labels, Mapping):
                ostensive = {
                    str(k): ([str(v)] if isinstance(v, str) else [str(x) for x in v])
                    for k, v in raw_labels.items()
                }
            res = self._bridge.commit_scene_to_book_knowledge(
                ws,
                tenant_id=tenant_id,
                scene_id=scene_id,
                lexicon=params.get("lexicon"),
                ostensive_labels=ostensive,
            )
            return {
                "ok": True,
                "capability": cap,
                "tenant_id": tenant_id,
                "scene_id": scene_id,
                "linked_concept_ids": list(res.linked_concept_ids),
                "grounded_concept_ids": list(res.grounded_concept_ids),
                "linked_percept_ids": list(res.linked_percept_ids),
                "bound_words": list(res.bound_words),
            }

        if cap == "multimodal.verify_book_beliefs":
            checks = self._bridge.commit_book_verification(
                ws,
                tenant_id=tenant_id,
                scene_id=scene_id,
            )
            return {
                "ok": True,
                "capability": cap,
                "tenant_id": tenant_id,
                "scene_id": scene_id,
                "checks": [
                    {
                        "belief_id": c.belief_id,
                        "statement": c.statement,
                        "verdict": c.verdict,
                        "evidence_node_ids": list(c.evidence_node_ids),
                        "measured_value": c.measured_value,
                        "expected_summary": c.expected_summary,
                    }
                    for c in checks
                ],
            }

        if cap == "multimodal.learn_visual":
            img_b = _decode_bytes_arg(params, "image_bytes", "image_b64")
            label = str(params.get("concept_label") or "").strip()
            raw_bbox = params.get("bbox")
            bbox = (
                (
                    float(raw_bbox[0]),
                    float(raw_bbox[1]),
                    float(raw_bbox[2]),
                    float(raw_bbox[3]),
                )
                if isinstance(raw_bbox, Sequence) and len(raw_bbox) >= 4
                else None
            )
            node = self._vis_engine.learn_concept_from_image(
                ws,
                img_b,
                concept_label=label,
                tenant_id=tenant_id,
                bbox=bbox,
                use_native=bool(params.get("use_native", True)),
            )
            return {
                "ok": True,
                "capability": cap,
                "tenant_id": tenant_id,
                "concept_id": node.id,
                "concept_label": node.concept_name,
                "exemplar_count": node.exemplar_count,
            }

        if cap == "multimodal.learn_speech":
            wav_b = _decode_bytes_arg(params, "wav_bytes", "wav_b64")
            word = str(params.get("word") or "").strip()
            self._spk_engine.seed_phonetic_priors(ws, tenant_id=tenant_id)
            anode = self._spk_engine.learn_spoken_word(
                ws,
                wav_b,
                word=word,
                tenant_id=tenant_id,
                speaker_id=str(params.get("speaker_id") or ""),
                lang=str(params.get("lang") or "en"),
                use_native=bool(params.get("use_native", True)),
            )
            return {
                "ok": True,
                "capability": cap,
                "tenant_id": tenant_id,
                "concept_id": anode.id,
                "word": anode.semantic_label or anode.label,
                "observation_count": anode.observation_count,
            }

        if cap == "multimodal.dialogue":
            dlg = MultimodalDialogueRuntime(workspace=ws, bridge=self._bridge)
            lang = str(params.get("language") or "en")
            use_native = bool(params.get("use_native", True))
            if params.get("wav_bytes") is not None or params.get("wav_b64") is not None:
                wav_b = _decode_bytes_arg(params, "wav_bytes", "wav_b64")
                turn = dlg.process_speech_wav(
                    wav_b,
                    tenant_id=tenant_id,
                    scene_id=scene_id,
                    language=lang,
                    use_native=use_native,
                )
            else:
                text = str(params.get("text") or "").strip()
                turn = dlg.process_text(
                    text,
                    tenant_id=tenant_id,
                    scene_id=scene_id,
                    language=lang,
                )
            res_dict: dict[str, Any] = {
                "ok": True,
                "capability": cap,
                "tenant_id": tenant_id,
                "scene_id": scene_id,
                "turn": asdict(turn),
            }
            if params.get("synthesize_voice"):
                try:
                    sp_wav = synthesize_text_speech(turn.answer, use_native=use_native)
                    res_dict["audio_wav_b64"] = base64.b64encode(sp_wav).decode("ascii")
                except ValueError:
                    pass
            return res_dict

        if cap == "multimodal.resolve_curiosity":
            hyp_id = str(params.get("hypothesis_id") or "").strip()
            label = str(params.get("label") or "").strip()
            img_opt = (
                _decode_bytes_arg(params, "image_bytes", "image_b64")
                if (params.get("image_bytes") is not None or params.get("image_b64") is not None)
                else None
            )
            wav_opt = (
                _decode_bytes_arg(params, "wav_bytes", "wav_b64")
                if (params.get("wav_bytes") is not None or params.get("wav_b64") is not None)
                else None
            )
            out = self._active_learner.resolve_curiosity_with_label(
                ws,
                hypothesis_id=hyp_id,
                label=label,
                tenant_id=tenant_id,
                image_bytes=img_opt,
                wav_bytes=wav_opt,
                use_native=bool(params.get("use_native", True)),
            )
            return {
                "ok": True,
                "capability": cap,
                "tenant_id": tenant_id,
                "outcome": asdict(out),
            }

        raise ValueError(f"Unsupported multimodal capability: {cap!r}")


__all__ = ["MULTIMODAL_CAPABILITIES", "MultimodalCapabilityExecutor"]
