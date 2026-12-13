"""Word-blind smart-home conversation adapter delegating to core Pure-HCIR pragmatics."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from hbllm.hcir.graph import ConstructionNode, SkillNode
from hbllm.hcir.language.core.semantic_frame import FrameType
from hbllm.hcir.nodes import WorldVariableNode
from hbllm.runtime.providers.cognition import CognitionRequest

if TYPE_CHECKING:
    from hbllm.hcir.kernel.normative import PrincipalContext
    from plugins.hbllm_home_assistant.bridge import HomeActionOutcome, HomeAssistantBridge


@dataclass(frozen=True)
class ConversationReply:
    """Structured response from ``HomeConversationPlugin``."""

    text: str
    mode: str
    language: str
    pragmatic_act: str = ""
    construction_id: str = ""
    action_outcome: HomeActionOutcome | None = None
    used_outer_llm: bool = False
    epistemic_modality: str = "factual"


class HomeConversationPlugin:
    """Delegate casual, multilingual, and grounded home chat to core Pure-HCIR pragmatics.

    Contains zero hardcoded natural-language greetings, farewells, acknowledgments,
    or canned replies:
    - Casual & multilingual turns delegate directly to core ``process_dialogue()``
      (backed by ``PragmaticDialogueEngine`` and ``.hcir`` construction seeds).
    - New household phrases and generalized templates are induced bottom-up via
      ``teach_phrase()`` and ``teach_examples()``.
    - Optional outer ``casual_llm_provider`` runs strictly read-only when core abstains.
    """

    def __init__(
        self,
        system: Any,
        *,
        tenant_id: str,
        bridge: HomeAssistantBridge | None = None,
        casual_llm_provider: Any | None = None,
    ) -> None:
        self._system = system
        self._tenant_id = tenant_id
        self._bridge = bridge
        self._casual_llm_provider = casual_llm_provider

    def _ensure_language_runtime(self) -> Any:
        lang_rt = self._system.services.language_runtime
        if lang_rt is None:
            self._system.process_dialogue("", speaker_id="_init")
            lang_rt = self._system.services.language_runtime
        if lang_rt is not None and self._system.tiered_workspace is not None:
            sync_fn = getattr(lang_rt, "_sync_tiered_workspace", None)
            if callable(sync_fn):
                sync_fn(self._system.tiered_workspace)
        return lang_rt

    def _call_outer_casual_llm(self, text: str, *, language: str) -> str | None:
        if self._casual_llm_provider is None:
            return None
        req = CognitionRequest(
            intent="casual_banter_read_only",
            cognitive_state_summary={
                "user_message": text,
                "language": language,
                "mode": "casual_social_only",
            },
            constraints=[
                "Do NOT invent sensor readings, home states, or factual claims.",
                "Do NOT emit device commands; home control runs solely via Pure-HCIR governance.",
                "Respond briefly and warmly.",
            ],
            goals=["Respond conversationally while remaining strictly read-only."],
            reasoning_budget_tokens=256,
        )
        reason_fn = getattr(self._casual_llm_provider, "reason_sync", None)
        if not callable(reason_fn):
            return None
        res = reason_fn(req)
        out = str(getattr(res, "conclusion", "") or "").strip()
        return out or None

    def reply(
        self,
        text: str,
        *,
        speaker_id: str = "home_user",
        principal: PrincipalContext | None = None,
        language: str | None = None,
    ) -> ConversationReply:
        """Process a household utterance via core Pure-HCIR pragmatics, falling back only if unknown."""
        turn = self._system.process_dialogue(
            text,
            speaker_id=speaker_id,
            language=language,
            principal=principal,
        )
        lang = str(getattr(turn, "language", None) or language or "en")
        frame = getattr(turn, "semantic_frame", None)
        frame_type = getattr(frame, "frame_type", None)
        predicate = str(getattr(frame, "predicate", "") or "")
        ep = getattr(turn, "epistemic_state", None)
        is_known = True if ep is None else bool(getattr(ep, "is_known", True))
        resp = str(getattr(turn, "response_text", "") or "").strip()
        cxn_id = str(getattr(ep, "target_subject", "") or "") if ep is not None else ""

        if bool(getattr(turn, "is_success", False)) and frame_type == FrameType.SOCIAL and is_known:
            return ConversationReply(
                text=resp,
                mode="hcir_social",
                language=lang,
                pragmatic_act=predicate,
                construction_id=cxn_id,
                used_outer_llm=False,
                epistemic_modality="conversational_context",
            )

        if bool(getattr(turn, "is_success", False)) and is_known and resp:
            return ConversationReply(
                text=resp,
                mode="hcir_knowledge",
                language=lang,
                pragmatic_act=predicate,
                construction_id=cxn_id,
                used_outer_llm=False,
                epistemic_modality="factual",
            )

        outer_reply = self._call_outer_casual_llm(text, language=lang)
        if outer_reply is not None:
            return ConversationReply(
                text=outer_reply,
                mode="outer_llm_casual",
                language=lang,
                used_outer_llm=True,
                epistemic_modality="fictional",
            )

        return ConversationReply(
            text=resp,
            mode="hcir_abstain",
            language=lang,
            pragmatic_act=predicate,
            construction_id=cxn_id,
            used_outer_llm=False,
            epistemic_modality="factual",
        )

    def teach_phrase(
        self,
        input_text: str,
        response_text: str,
        *,
        language: str = "en",
        pragmatic_act: str = "home_exchange",
    ) -> tuple[ConstructionNode, SkillNode]:
        """Teach a new conversational exchange bottom-up via core ``observe_conversation_pair``."""
        lang_rt = self._ensure_language_runtime()
        pair: tuple[ConstructionNode, SkillNode] = lang_rt.observe_conversation_pair(
            input_text,
            response_text,
            language=language,
            pragmatic_act=pragmatic_act,
            tenant_id=self._tenant_id,
        )
        return pair

    def teach_examples(
        self,
        pairs: Sequence[tuple[str, str]],
        *,
        language: str = "en",
        pragmatic_act: str = "home_induced",
        min_support: int = 2,
    ) -> list[tuple[ConstructionNode, SkillNode]]:
        """Induce generalized conversational templates bottom-up via core anti-unification."""
        lang_rt = self._ensure_language_runtime()
        induced: list[tuple[ConstructionNode, SkillNode]] = lang_rt.observe_conversation_examples(
            pairs,
            language=language,
            pragmatic_act=pragmatic_act,
            tenant_id=self._tenant_id,
            min_support=min_support,
        )
        return induced

    def record_feedback(self, construction_id: str, *, positive: bool) -> bool:
        """Update the Beta posterior on a learned conversational construction."""
        lang_rt = self._ensure_language_runtime()
        return bool(
            lang_rt.record_conversation_feedback(
                construction_id,
                positive=positive,
                tenant_id=self._tenant_id,
            )
        )

    def home_status_snapshot(self) -> dict[str, dict[str, Any]]:
        """Return structured tenant-scoped sensor variables without hardcoded prose."""
        ws = getattr(self._system, "workspace", None)
        snapshot: dict[str, dict[str, Any]] = {}
        if ws is None or getattr(ws, "graph", None) is None:
            return snapshot
        for node in ws.graph.all_nodes():
            if not isinstance(node, WorldVariableNode):
                continue
            if node.scope.tenant_id != self._tenant_id:
                continue
            label = node.variable_name or node.id
            snapshot[label] = {"value": node.value, "unit": node.unit}
        return dict(sorted(snapshot.items()))
