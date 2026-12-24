"""Unified LLM-Free Multimodal Dialogue & Calibrated Explanation Runtime.

Answers queries, accepts multimodal assertions/teachings, executes verification commands,
and accepts spoken WAV turns (via Pure-Native HBLLM ``NativeSpeechGroundingEngine``) over
the shared transactional HCIR workspace (Vision + OCR + Natural Concepts + Audio/Speech
+ Video/Motion + Sensors + Book Knowledge).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from hbllm.hcir.grounding.audio.de_renderer import AudioToSymbolicDeRenderer
from hbllm.hcir.grounding.audio.native_speech import NativeSpeechGroundingEngine
from hbllm.hcir.grounding.knowledge_bridge import (
    BookEvidenceCheck,
    MultimodalConceptProfile,
    MultimodalKnowledgeBridge,
    _classify_node_modality,
    _extract_tokens,
    _is_readable_belief,
    _is_readable_concept,
)
from hbllm.hcir.language.core.gateway import HCIRGateway
from hbllm.hcir.language.core.semantic_frame import FrameType, LanguageMetadata, SemanticFrame
from hbllm.hcir.language.english.parser import EnglishParser
from hbllm.hcir.language.runtime import MultilingualLanguageRuntime
from hbllm.hcir.nodes import (
    BeliefNode,
    ConceptNode,
    EventNode,
    GroundedConceptNode,
    NodeLifecycle,
    PhysicalEntityNode,
    PredictionErrorNode,
    WorldVariableNode,
)
from hbllm.hcir.workspace import HCIRWorkspaceState

_QUERY_STOP_WORDS = frozenset(
    {
        "what",
        "where",
        "when",
        "why",
        "how",
        "who",
        "which",
        "is",
        "are",
        "was",
        "were",
        "do",
        "does",
        "did",
        "can",
        "could",
        "would",
        "should",
        "will",
        "the",
        "a",
        "an",
        "in",
        "on",
        "at",
        "to",
        "of",
        "for",
        "about",
        "with",
        "from",
        "by",
        "and",
        "or",
        "tell",
        "me",
        "show",
        "explain",
        "describe",
        "check",
        "verify",
        "report",
        "see",
        "saw",
        "hear",
        "heard",
        "say",
        "said",
        "read",
        "know",
        "there",
        "any",
        "scene",
        "book",
        "sensor",
        "sensors",
        "audio",
        "sound",
        "speech",
        "video",
        "motion",
        "visual",
        "image",
        "status",
        "state",
        "current",
        "now",
        "live",
        "anything",
        "everything",
        "overall",
        "all",
    }
)
_SCENE_SUMMARY_HINTS = frozenset(
    {
        "scene",
        "everything",
        "anything",
        "overall",
        "summary",
        "sensors",
        "sensor",
        "video",
        "audio",
        "visual",
        "motion",
    }
)
_CONTRADICTION_HINTS = frozenset(
    {
        "contradict",
        "contradiction",
        "contradictions",
        "conflict",
        "mismatch",
        "wrong",
        "error",
        "warning",
        "alarm",
    }
)
_COMMAND_VERBS = frozenset({"verify", "ground", "link", "check", "inspect", "reconcile"})
_ASSERTION_AUX_RE = re.compile(
    r"\b(?:is|are|was|were|has|have|contains|exceeds|reads|equals)\b", re.I
)


@dataclass(frozen=True)
class MultimodalDialogueTurn:
    """Grounded, calibrated response from ``MultimodalDialogueRuntime``."""

    query: str
    language: str
    intent: str
    answer: str
    confidence: float
    uncertainty: float
    is_known: bool
    cited_node_ids: tuple[str, ...] = ()
    modalities_used: tuple[str, ...] = ()
    verification_verdicts: tuple[dict[str, Any], ...] = ()
    grounded_frame_type: str = "query"
    source_language: str = "en"
    epistemic_status: str = "observed"
    confidence_kind: str = "evidence_derived"
    proposal_only: bool = False


def _strip_clause_words(text: str) -> list[str]:
    return [tok for tok in _extract_tokens(text) if tok not in _QUERY_STOP_WORDS and len(tok) >= 2]


def _classify_intent(text: str, frame: SemanticFrame) -> str:
    stripped = text.strip()
    lower = stripped.lower()
    if stripped.endswith("?") or any(
        lower.startswith(prefix)
        for prefix in (
            "what ",
            "where ",
            "why ",
            "how ",
            "who ",
            "which ",
            "is ",
            "are ",
            "do ",
            "does ",
            "can ",
            "tell me",
            "show me",
            "explain ",
        )
    ):
        return "query"
    if frame.frame_type == FrameType.QUERY:
        return "query"
    first_word = lower.split()[0] if lower.split() else ""
    if first_word in _COMMAND_VERBS or frame.frame_type == FrameType.COMMAND:
        if any(w in lower for w in _CONTRADICTION_HINTS) and "?" in stripped:
            return "query"
        return "command"
    if _ASSERTION_AUX_RE.search(lower) or frame.frame_type == FrameType.ASSERTION:
        return "assertion"
    return "query"


class MultimodalDialogueRuntime:
    """LLM-free multilingual conversational & speech-enabled multimodal grounding runtime."""

    def __init__(
        self,
        workspace: HCIRWorkspaceState | None = None,
        *,
        language_runtime: MultilingualLanguageRuntime | None = None,
        bridge: MultimodalKnowledgeBridge | None = None,
    ) -> None:
        self._workspace = workspace if workspace is not None else HCIRWorkspaceState()
        self._lang = (
            language_runtime
            if language_runtime is not None
            else MultilingualLanguageRuntime(self._workspace.graph, workspace=self._workspace)
        )
        self._bridge = bridge if bridge is not None else MultimodalKnowledgeBridge()
        self._gateway = HCIRGateway(self._workspace.graph, workspace=self._workspace)
        self._audio_de = AudioToSymbolicDeRenderer()
        self._speech_engine = NativeSpeechGroundingEngine()
        self._en_parser = EnglishParser()

    @property
    def workspace(self) -> HCIRWorkspaceState:
        return self._workspace

    def _safe_parse(self, text: str, *, language: str) -> SemanticFrame:
        try:
            return self._en_parser.parse(text)
        except Exception:
            return SemanticFrame(
                frame_type=FrameType.QUERY,
                metadata=LanguageMetadata(language=language),
            )

    def _gather_scene_evidence(
        self,
        *,
        tenant_id: str,
        scene_id: str,
        principal_id: str | None = None,
    ) -> dict[str, Any]:
        graph = self._workspace.graph
        visual_labels: list[str] = []
        ocr_texts: list[str] = []
        motion_kinds: list[str] = []
        speech_texts: list[str] = []
        acoustic_kinds: list[str] = []
        sensor_readings: list[str] = []
        prediction_errors: list[PredictionErrorNode] = []
        cited: list[str] = []

        for node in graph.all_nodes():
            if not self._node_visible_to_principal(node, tenant_id, principal_id):
                continue
            mod = _classify_node_modality(node)
            if mod == "vision" and isinstance(node, PhysicalEntityNode):
                cited.append(node.id)
                if node.entity_type == "visual_text":
                    txt = str(node.properties.get("text") or node.name or "").strip()
                    if txt:
                        ocr_texts.append(txt)
                elif node.entity_type == "natural_visual_object":
                    lbl = str(node.properties.get("semantic_label") or node.name or "").strip()
                    if lbl:
                        visual_labels.append(lbl)
                else:
                    visual_labels.append(
                        str(node.properties.get("kind") or node.entity_type or node.name)
                    )
            elif mod == "motion":
                cited.append(node.id)
                if isinstance(node, EventNode):
                    motion_kinds.append(node.event_kind)
            elif mod == "audio" and isinstance(node, EventNode):
                cited.append(node.id)
                if node.event_kind == "acoustic_speech":
                    txt = str(
                        node.event_data.get("speech", {}).get("text")
                        if isinstance(node.event_data.get("speech"), dict)
                        else node.event_data.get("text") or node.event_data.get("transcript") or ""
                    ).strip()
                    if not txt and isinstance(node.event_data.get("sound_form"), dict):
                        txt = str(node.event_data["sound_form"].get("text") or "").strip()
                    if txt:
                        speech_texts.append(txt)
                else:
                    acoustic_kinds.append(node.event_kind)
            elif mod == "sensory" and isinstance(node, WorldVariableNode):
                cited.append(node.id)
                unit = f" {node.unit}" if node.unit else ""
                sensor_readings.append(f"{node.variable_name}={node.value}{unit}")
            elif isinstance(node, PredictionErrorNode):
                prediction_errors.append(node)
                cited.append(node.id)

        checks = self._bridge.verify_book_beliefs_against_perception(
            graph, tenant_id=tenant_id, scene_id=scene_id
        )[0]
        return {
            "visual_labels": sorted(set(visual_labels)),
            "ocr_texts": sorted(set(ocr_texts)),
            "motion_kinds": sorted(set(motion_kinds)),
            "speech_texts": speech_texts,
            "acoustic_kinds": sorted(set(acoustic_kinds)),
            "sensor_readings": sensor_readings,
            "checks": checks,
            "prediction_errors": prediction_errors,
            "cited": sorted(set(cited)),
        }

    @staticmethod
    def _node_visible_to_principal(node: Any, tenant_id: str, principal_id: str | None) -> bool:
        """Enforce canonical Scope ACL (user_id, security_level, legacy owner_principal_id) (CU-R03)."""
        scope = getattr(node, "scope", None)
        if scope is None:
            return False
        if getattr(node, "lifecycle", None) == NodeLifecycle.FORGOTTEN:
            return False
        props = getattr(node, "properties", None) or {}
        allows_fn = getattr(scope, "allows_principal", None)
        if callable(allows_fn):
            return bool(
                allows_fn(
                    tenant_id=tenant_id,
                    principal_id=principal_id,
                    properties=props,
                )
            )
        if getattr(scope, "tenant_id", None) != tenant_id:
            return False
        owner_pid = str(props.get("owner_principal_id") or "").strip()
        if owner_pid and (not principal_id or owner_pid != principal_id):
            return False
        return True

    def _find_matching_concepts(
        self,
        terms: list[str],
        *,
        tenant_id: str,
        principal_id: str | None = None,
    ) -> list[MultimodalConceptProfile]:
        profiles: list[MultimodalConceptProfile] = []
        seen_ids: set[str] = set()
        graph = self._workspace.graph
        term_set = set(terms)

        for node in graph.all_nodes():
            if not self._node_visible_to_principal(node, tenant_id, principal_id):
                continue
            if not _is_readable_concept(node, tenant_id) or not isinstance(node, ConceptNode):
                continue
            lbl_tokens = set(_extract_tokens(node.label))
            def_tokens = set(_extract_tokens(node.definition))
            if lbl_tokens & term_set or (
                len(term_set) == 1
                and def_tokens & term_set
                and any(t in node.label.lower() for t in term_set)
            ):
                prof = self._bridge.recall_concept_modalities(
                    graph, node.label, tenant_id=tenant_id
                )
                if prof is not None and prof.concept_id not in seen_ids:
                    seen_ids.add(prof.concept_id)
                    profiles.append(prof)
        return profiles

    def _find_direct_evidence_for_terms(
        self,
        terms: list[str],
        *,
        tenant_id: str,
        principal_id: str | None = None,
    ) -> tuple[list[str], list[str], list[str]]:
        """Search tenant/principal-scoped percepts/beliefs/grounded concepts directly."""
        term_set = set(terms)
        lines: list[str] = []
        mods: set[str] = set()
        cited: list[str] = []
        for node in self._workspace.graph.all_nodes():
            if not self._node_visible_to_principal(node, tenant_id, principal_id):
                continue
            if isinstance(node, PhysicalEntityNode):
                tokens = (
                    set(_extract_tokens(node.name))
                    | set(_extract_tokens(str(node.properties.get("semantic_label") or "")))
                    | set(_extract_tokens(str(node.properties.get("text") or "")))
                )
                if tokens & term_set:
                    mods.add(_classify_node_modality(node) or "vision")
                    cited.append(node.id)
                    lbl = (
                        node.properties.get("semantic_label")
                        or node.properties.get("text")
                        or node.name
                    )
                    lines.append(f"Visual detection '{lbl}' ({node.entity_type}, node={node.id}).")
            elif isinstance(node, WorldVariableNode):
                if set(_extract_tokens(node.variable_name)) & term_set:
                    mods.add("sensory")
                    cited.append(node.id)
                    unit = f" {node.unit}" if node.unit else ""
                    lines.append(f"Sensor '{node.variable_name}' measures {node.value}{unit}.")
            elif isinstance(node, EventNode):
                txt = str(node.event_data.get("text") or node.event_data.get("transcript") or "")
                if not txt and isinstance(node.event_data.get("sound_form"), dict):
                    txt = str(node.event_data["sound_form"].get("text") or "")
                if (set(_extract_tokens(txt)) | set(_extract_tokens(node.event_kind))) & term_set:
                    mod = _classify_node_modality(node) or "audio"
                    mods.add(mod)
                    cited.append(node.id)
                    if txt:
                        lines.append(f"Heard speech '{txt}' (t={node.event_timestamp:.2f}s).")
                    else:
                        lines.append(
                            f"Observed {mod} event '{node.event_kind}' (t={node.event_timestamp:.2f}s)."
                        )
            elif isinstance(node, GroundedConceptNode):
                lbl = str(node.properties.get("semantic_label") or node.concept_name or "")
                if set(_extract_tokens(lbl)) & term_set:
                    mods.add("vision")
                    cited.append(node.id)
                    lines.append(
                        f"Learned visual prototype '{lbl}' ({node.exemplar_count} exemplars)."
                    )
            elif _is_readable_belief(node, tenant_id) and isinstance(node, BeliefNode):
                if set(_extract_tokens(node.statement)) & term_set:
                    mods.add("book")
                    cited.append(node.id)
                    lines.append(f"Knowledge claim: '{node.statement}'.")
        return lines, sorted(mods), cited

    def process_text(
        self,
        text: str,
        *,
        tenant_id: str,
        scene_id: str = "default",
        language: str = "en",
        read_only: bool = False,
        principal_id: str | None = None,
    ) -> MultimodalDialogueTurn:
        """Process a conversational text turn across principal-scoped modalities & book knowledge."""
        if not tenant_id:
            raise ValueError("tenant_id must be non-empty")
        eff_principal = (
            principal_id.strip() if isinstance(principal_id, str) and principal_id.strip() else None
        )
        raw = text.strip()
        if not raw:
            return MultimodalDialogueTurn(
                query=text,
                language=language,
                intent="query",
                answer="No input text was provided.",
                confidence=0.1,
                uncertainty=0.9,
                is_known=False,
                source_language=language,
                epistemic_status="unknown",
                confidence_kind="unmeasured",
            )

        en_text = raw
        if language != "en":
            translated = self._lang.translate(raw, source_lang=language, target_lang="en")
            if translated and translated.strip():
                en_text = translated.strip()

        frame = self._safe_parse(en_text, language="en")
        intent = _classify_intent(en_text, frame)
        verdicts_out: list[dict[str, Any]] = []

        if intent == "assertion":
            if read_only:
                return MultimodalDialogueTurn(
                    query=raw,
                    language=language,
                    intent="assertion",
                    answer="Attributed statement received in read-only mode (not ingested or verified).",
                    confidence=0.5,
                    uncertainty=0.5,
                    is_known=False,
                    modalities_used=("language",),
                    grounded_frame_type=str(frame.frame_type.value),
                    source_language=language,
                    epistemic_status="attributed",
                    confidence_kind="attributed_claim",
                    proposal_only=True,
                )
            self._lang.process_utterance(en_text, language="en")
            from hbllm.hcir.language.reading_curriculum import ReadingCurriculumIngestor

            ReadingCurriculumIngestor().ingest_book(
                en_text,
                self._workspace,
                source_name="dialogue_assertion",
                tenant_id=tenant_id,
            )
            kb = self._bridge.commit_scene_to_book_knowledge(
                self._workspace, tenant_id=tenant_id, scene_id=scene_id
            )
            assert_checks = self._bridge.commit_book_verification(
                self._workspace, tenant_id=tenant_id, scene_id=scene_id
            )
            verdicts_out = [
                {
                    "belief_id": c.belief_id,
                    "statement": c.statement,
                    "verdict": c.verdict,
                    "measured_value": c.measured_value,
                }
                for c in assert_checks
            ]
            sup_cnt = sum(1 for c in assert_checks if c.verdict == "supports")
            con_cnt = sum(1 for c in assert_checks if c.verdict == "contradicts")
            if assert_checks:
                conf = round(sup_cnt / len(assert_checks), 3)
            else:
                conf = 0.5
            is_verified = sup_cnt > 0 and con_cnt == 0
            answer = (
                f"Recorded attributed claim and linked {len(kb.linked_concept_ids)} concept(s) "
                f"({sup_cnt} supported, {con_cnt} contradicted)."
            )
            return MultimodalDialogueTurn(
                query=raw,
                language=language,
                intent="assertion",
                answer=answer,
                confidence=conf,
                uncertainty=round(1.0 - conf, 3),
                is_known=is_verified,
                cited_node_ids=kb.linked_concept_ids,
                modalities_used=("language", "book"),
                verification_verdicts=tuple(verdicts_out),
                grounded_frame_type=str(frame.frame_type.value),
                source_language=language,
                epistemic_status="attributed",
                confidence_kind="attributed_claim",
            )

        if intent == "command":
            if read_only:
                return MultimodalDialogueTurn(
                    query=raw,
                    language=language,
                    intent="command",
                    answer="Command proposal received in read-only mode (not executed or committed).",
                    confidence=0.5,
                    uncertainty=0.5,
                    is_known=False,
                    modalities_used=("language",),
                    grounded_frame_type=str(frame.frame_type.value),
                    source_language=language,
                    epistemic_status="proposed",
                    confidence_kind="proposal_only",
                    proposal_only=True,
                )
            kb = self._bridge.commit_scene_to_book_knowledge(
                self._workspace, tenant_id=tenant_id, scene_id=scene_id
            )
            cmd_checks = self._bridge.commit_book_verification(
                self._workspace, tenant_id=tenant_id, scene_id=scene_id
            )
            verdicts_out = [
                {
                    "belief_id": c.belief_id,
                    "statement": c.statement,
                    "verdict": c.verdict,
                    "measured_value": c.measured_value,
                }
                for c in cmd_checks
            ]
            sup_cnt = sum(1 for c in cmd_checks if c.verdict == "supports")
            con_cnt = sum(1 for c in cmd_checks if c.verdict == "contradicts")
            cmd_conf = round(sup_cnt / len(cmd_checks), 3) if cmd_checks else 0.5
            answer = (
                f"Linked {len(kb.linked_concept_ids)} concept(s) and verified {len(cmd_checks)} book claim(s): "
                f"{sup_cnt} supported, {con_cnt} contradicted."
            )
            return MultimodalDialogueTurn(
                query=raw,
                language=language,
                intent="command",
                answer=answer,
                confidence=cmd_conf,
                uncertainty=round(1.0 - cmd_conf, 3),
                is_known=sup_cnt > 0 and con_cnt == 0,
                cited_node_ids=kb.linked_concept_ids,
                modalities_used=("vision", "motion", "audio", "sensory", "book"),
                verification_verdicts=tuple(verdicts_out),
                grounded_frame_type=str(frame.frame_type.value),
                source_language=language,
                epistemic_status="proposed",
                confidence_kind="proposal_only",
                proposal_only=True,
            )

        # QUERY resolution
        lower_tokens = set(_extract_tokens(en_text))
        terms = _strip_clause_words(en_text)
        scene_ev = self._gather_scene_evidence(
            tenant_id=tenant_id, scene_id=scene_id, principal_id=eff_principal
        )
        checks: list[BookEvidenceCheck] = scene_ev["checks"]
        verdicts_out = [
            {
                "belief_id": c.belief_id,
                "statement": c.statement,
                "verdict": c.verdict,
                "measured_value": c.measured_value,
            }
            for c in checks
        ]

        # Contradiction / anomaly-focused query
        if lower_tokens & _CONTRADICTION_HINTS and not (
            terms and not (lower_tokens & _CONTRADICTION_HINTS)
        ):
            bad = [c for c in checks if c.verdict == "contradicts"]
            if bad:
                details = "; ".join(
                    f"Book claim '{c.statement}' contradicted (measured={c.measured_value})"
                    for c in bad
                )
                bad_ev_ids = tuple(sorted({eid for c in bad for eid in c.evidence_node_ids}))
                return MultimodalDialogueTurn(
                    query=raw,
                    language=language,
                    intent="query",
                    answer=f"Detected {len(bad)} contradiction(s): {details}",
                    confidence=0.93,
                    uncertainty=0.07,
                    is_known=True,
                    cited_node_ids=bad_ev_ids,
                    modalities_used=("sensory", "book"),
                    verification_verdicts=tuple(verdicts_out),
                    grounded_frame_type="query",
                )
            if checks:
                all_ev_ids = tuple(sorted({eid for c in checks for eid in c.evidence_node_ids}))
                return MultimodalDialogueTurn(
                    query=raw,
                    language=language,
                    intent="query",
                    answer=f"No contradictions found; {len(checks)} checked belief(s) are consistent with observations.",
                    confidence=0.88,
                    uncertainty=0.12,
                    is_known=True,
                    cited_node_ids=all_ev_ids,
                    modalities_used=("book",),
                    verification_verdicts=tuple(verdicts_out),
                    grounded_frame_type="query",
                )

        # Concept-specific multimodal query
        profiles = self._find_matching_concepts(
            terms, tenant_id=tenant_id, principal_id=eff_principal
        )
        if profiles:
            parts: list[str] = []
            mods_used: set[str] = {"book"}
            cited_ids: list[str] = []
            rel_checks: list[dict[str, Any]] = []
            for prof in profiles:
                cited_ids.append(prof.concept_id)
                mod_bits: list[str] = []
                if prof.visual_node_ids:
                    mods_used.add("vision")
                    vis_desc = self._describe_visual_nodes(prof.visual_node_ids)
                    mod_bits.append(f"vision=[{vis_desc}]")
                    cited_ids.extend(prof.visual_node_ids)
                if prof.motion_node_ids:
                    mods_used.add("motion")
                    mot_desc = self._describe_motion_nodes(prof.motion_node_ids)
                    mod_bits.append(f"motion=[{mot_desc}]")
                    cited_ids.extend(prof.motion_node_ids)
                if prof.audio_node_ids:
                    mods_used.add("audio")
                    aud_desc = self._describe_audio_nodes(prof.audio_node_ids)
                    mod_bits.append(f"audio=[{aud_desc}]")
                    cited_ids.extend(prof.audio_node_ids)
                if prof.sensory_node_ids:
                    mods_used.add("sensory")
                    sen_desc = self._describe_sensory_nodes(prof.sensory_node_ids)
                    mod_bits.append(f"sensory=[{sen_desc}]")
                    cited_ids.extend(prof.sensory_node_ids)

                prof_ev_ids = set(
                    prof.visual_node_ids
                    + prof.motion_node_ids
                    + prof.audio_node_ids
                    + prof.sensory_node_ids
                )
                for c in checks:
                    if (
                        c.belief_id in prof.book_belief_ids
                        or prof.label.lower() in c.statement.lower()
                        or bool(prof_ev_ids & set(c.evidence_node_ids))
                    ):
                        rel_checks.append(
                            {
                                "belief_id": c.belief_id,
                                "statement": c.statement,
                                "verdict": c.verdict,
                                "measured_value": c.measured_value,
                            }
                        )
                        mod_bits.append(
                            f"verification={c.verdict} (statement='{c.statement}', measured={c.measured_value})"
                        )
                if prof.definition and not mod_bits:
                    mod_bits.append(f"book_def='{prof.definition}'")
                summary_str = (
                    ", ".join(mod_bits)
                    if mod_bits
                    else "concept present without live sensor detections"
                )
                parts.append(f"{prof.label}: {summary_str}")

            return MultimodalDialogueTurn(
                query=raw,
                language=language,
                intent="query",
                answer=" | ".join(parts),
                confidence=0.90,
                uncertainty=0.10,
                is_known=True,
                cited_node_ids=tuple(sorted(set(cited_ids))),
                modalities_used=tuple(sorted(mods_used)),
                verification_verdicts=tuple(rel_checks or verdicts_out),
                grounded_frame_type="query",
            )

        # Direct entity/sensor/speech lookup if no ConceptNode label matched
        direct_lines, direct_mods, direct_cited = self._find_direct_evidence_for_terms(
            terms, tenant_id=tenant_id, principal_id=eff_principal
        )
        if direct_lines:
            return MultimodalDialogueTurn(
                query=raw,
                language=language,
                intent="query",
                answer=" ".join(direct_lines),
                confidence=0.84,
                uncertainty=0.16,
                is_known=True,
                cited_node_ids=tuple(sorted(set(direct_cited))),
                modalities_used=tuple(direct_mods),
                verification_verdicts=tuple(verdicts_out),
                grounded_frame_type="query",
            )

        # General scene summary ONLY when query asked about the scene/modalities globally
        asks_scene = bool(lower_tokens & _SCENE_SUMMARY_HINTS) and (
            not terms or set(terms).issubset(_SCENE_SUMMARY_HINTS)
        )
        if asks_scene and scene_ev["cited"]:
            bits: list[str] = []
            mods: list[str] = []
            if scene_ev["visual_labels"] or scene_ev["ocr_texts"]:
                mods.append("vision")
                bits.append(f"visual={scene_ev['visual_labels']}, ocr={scene_ev['ocr_texts']}")
            if scene_ev["motion_kinds"]:
                mods.append("motion")
                bits.append(f"motion={scene_ev['motion_kinds']}")
            if scene_ev["speech_texts"] or scene_ev["acoustic_kinds"]:
                mods.append("audio")
                bits.append(
                    f"speech={scene_ev['speech_texts']}, sounds={scene_ev['acoustic_kinds']}"
                )
            if scene_ev["sensor_readings"]:
                mods.append("sensory")
                bits.append(f"sensors={scene_ev['sensor_readings']}")
            if checks:
                mods.append("book")
                bits.append(
                    "checks=[" + "; ".join(f"{c.verdict}:{c.statement}" for c in checks) + "]"
                )
            return MultimodalDialogueTurn(
                query=raw,
                language=language,
                intent="query",
                answer="Scene observations: " + " | ".join(bits),
                confidence=0.88,
                uncertainty=0.12,
                is_known=True,
                cited_node_ids=tuple(scene_ev["cited"]),
                modalities_used=tuple(mods),
                verification_verdicts=tuple(verdicts_out),
                grounded_frame_type="query",
            )

        # Calibrated abstention (unknown concept or missing grounded evidence)
        missing_str = ", ".join(terms) if terms else raw
        abstain = f"I have no grounded perceptual or book evidence for '{missing_str}'."
        if language != "en":
            trans_abstain = self._lang.translate(abstain, source_lang="en", target_lang=language)
            if trans_abstain and trans_abstain.strip():
                abstain = trans_abstain.strip()
        return MultimodalDialogueTurn(
            query=raw,
            language=language,
            intent="query",
            answer=abstain,
            confidence=0.15,
            uncertainty=0.85,
            is_known=False,
            cited_node_ids=(),
            modalities_used=(),
            verification_verdicts=(),
            grounded_frame_type="query",
        )

    def _describe_visual_nodes(self, ids: tuple[str, ...]) -> str:
        items: list[str] = []
        for nid in ids:
            n = self._workspace.graph.get_node(nid)
            if isinstance(n, PhysicalEntityNode):
                lbl = (
                    n.properties.get("semantic_label")
                    or n.properties.get("text")
                    or n.properties.get("kind")
                    or n.name
                )
                items.append(f"{lbl}")
        return ", ".join(sorted(set(items))) or f"{len(ids)} nodes"

    def _describe_motion_nodes(self, ids: tuple[str, ...]) -> str:
        items: list[str] = []
        for nid in ids:
            n = self._workspace.graph.get_node(nid)
            if isinstance(n, EventNode):
                items.append(n.event_kind)
            elif isinstance(n, PhysicalEntityNode):
                items.append(n.entity_type)
        return ", ".join(sorted(set(items))) or f"{len(ids)} nodes"

    def _describe_audio_nodes(self, ids: tuple[str, ...]) -> str:
        items: list[str] = []
        for nid in ids:
            n = self._workspace.graph.get_node(nid)
            if isinstance(n, EventNode):
                if n.event_kind == "acoustic_speech":
                    txt = str(n.event_data.get("text") or "")
                    if not txt and isinstance(n.event_data.get("sound_form"), dict):
                        txt = str(n.event_data["sound_form"].get("text") or "")
                    items.append(f"speech:'{txt}'" if txt else "speech")
                else:
                    items.append(n.event_kind)
        return ", ".join(sorted(set(items))) or f"{len(ids)} nodes"

    def _describe_sensory_nodes(self, ids: tuple[str, ...]) -> str:
        items: list[str] = []
        for nid in ids:
            n = self._workspace.graph.get_node(nid)
            if isinstance(n, WorldVariableNode):
                unit = f" {n.unit}" if n.unit else ""
                items.append(f"{n.variable_name}={n.value}{unit}")
        return ", ".join(items) or f"{len(ids)} nodes"

    def process_speech_wav(
        self,
        wav_bytes: bytes,
        *,
        tenant_id: str,
        scene_id: str = "default",
        language: str = "en",
        use_native: bool = True,
        read_only: bool = False,
        principal_id: str | None = None,
    ) -> MultimodalDialogueTurn:
        """Decode spoken WAV via Pure-Native HBLLM ``NativeSpeechGroundingEngine`` and answer."""
        if not tenant_id:
            raise ValueError("tenant_id must be non-empty")

        if read_only:
            aud_res = self._audio_de.de_render(
                wav_bytes,
                tenant_id=tenant_id,
                scene_id=scene_id,
                use_native=use_native,
                adaptive_noise_floor=True,
                auto_native_speech=True,
                speech_workspace=self._workspace,
                read_only=True,
            )
            speech_texts: list[str] = []
            speech_id_set = set(aud_res.speech_event_ids)
            for op in aud_res.operations:
                if op.node_id in speech_id_set and isinstance(op.node_data, dict):
                    ev_data = op.node_data.get("event_data") or {}
                    sp = ev_data.get("speech") if isinstance(ev_data, dict) else None
                    txt = str(sp.get("text") if isinstance(sp, dict) else "").strip()
                    if txt:
                        speech_texts.append(txt)
                else:
                    nd = getattr(op, "node", None)
                    if isinstance(nd, EventNode) and nd.id in speech_id_set:
                        sp = nd.event_data.get("speech")
                        txt = str(sp.get("text") if isinstance(sp, dict) else "").strip()
                        if txt:
                            speech_texts.append(txt)
        else:
            aud_res = self._audio_de.commit_to_workspace(
                self._workspace,
                wav_bytes,
                tenant_id=tenant_id,
                scene_id=scene_id,
                use_native=use_native,
                adaptive_noise_floor=True,
                auto_native_speech=True,
            )
            speech_texts = []
            for eid in aud_res.speech_event_ids:
                node = self._workspace.graph.get_node(eid)
                if isinstance(node, EventNode):
                    sp = node.event_data.get("speech")
                    txt = str(sp.get("text") if isinstance(sp, dict) else "").strip()
                    if txt:
                        speech_texts.append(txt)

        if not speech_texts:
            return MultimodalDialogueTurn(
                query="<spoken_audio>",
                language=language,
                intent="query",
                answer="Heard unknown or unlearned spoken audio; recorded unknown speech hypothesis.",
                confidence=0.15,
                uncertainty=0.85,
                is_known=False,
                cited_node_ids=tuple(aud_res.hypothesis_ids),
                modalities_used=("audio",),
                grounded_frame_type="query",
                epistemic_status="unknown",
                confidence_kind="unmeasured",
                proposal_only=read_only,
            )

        spoken_query = " ".join(speech_texts)
        turn = self.process_text(
            spoken_query,
            tenant_id=tenant_id,
            scene_id=scene_id,
            language=language,
            read_only=read_only,
            principal_id=principal_id,
        )
        cited = tuple(sorted(set(turn.cited_node_ids) | set(aud_res.speech_event_ids)))
        mods = tuple(sorted(set(turn.modalities_used) | {"audio"}))
        return MultimodalDialogueTurn(
            query=spoken_query,
            language=turn.language,
            intent=turn.intent,
            answer=turn.answer,
            confidence=turn.confidence,
            uncertainty=turn.uncertainty,
            is_known=turn.is_known,
            cited_node_ids=cited,
            modalities_used=mods,
            verification_verdicts=turn.verification_verdicts,
            grounded_frame_type=turn.grounded_frame_type,
            source_language=turn.source_language,
            epistemic_status=turn.epistemic_status,
            confidence_kind=turn.confidence_kind,
            proposal_only=turn.proposal_only,
        )


__all__ = ["MultimodalDialogueRuntime", "MultimodalDialogueTurn"]
