"""Word-Blind Multi-Turn Dialogue Construction Inducer (C4c).

Extracts adjacent ``(input_turn, reply_turn)`` pairs from conversational
datasets (``daily_dialog``, ``empathetic_dialogues``, ``blended_skill_talk``,
or generic ``dialogue_turns``), anti-unifies them via Rust
``hbllm_concept_extract.anti_unify_surface_pairs``, and commits generalized
``ConstructionNode(intent_type="converse")`` + executable ``SkillNode``s into
``TieredWorkspace`` with ADR 009 ``conversational_context`` tagging.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from hbllm.hcir.language.core.pragmatic_dialogue import PragmaticDialogueEngine


@dataclass(frozen=True)
class DialogueInductionStats:
    """Summary of offline multi-turn conversational construction induction."""

    dialogues_scanned: int
    turn_pairs_extracted: int
    constructions_induced: int
    skills_committed: int
    language: str
    tenant_id: str


def _normalize_utterance_list(raw_turns: Any) -> list[str]:
    turns: list[str] = []
    if not isinstance(raw_turns, list):
        return turns
    for item in raw_turns:
        if isinstance(item, str):
            s = item.strip()
            if s:
                turns.append(s)
        elif isinstance(item, Mapping):
            for key in ("content", "text", "utterance", "value"):
                val = item.get(key)
                if isinstance(val, str) and val.strip():
                    turns.append(val.strip())
                    break
    return turns


def extract_turn_pairs(row: Mapping[str, Any], adapter: str | None = None) -> list[tuple[str, str]]:
    """Extract adjacent ``(input_turn, reply_turn)`` pairs from one dataset row."""
    eff_adapter = (adapter or "dialogue_turns").strip().lower()

    if eff_adapter == "daily_dialog":
        turns = _normalize_utterance_list(row.get("dialog"))
        return [(turns[i], turns[i + 1]) for i in range(len(turns) - 1)]

    if eff_adapter == "empathetic_dialogues":
        turns = _normalize_utterance_list(row.get("dialog") or row.get("utterances"))
        if len(turns) >= 2:
            return [(turns[i], turns[i + 1]) for i in range(len(turns) - 1)]
        prompt = str(row.get("prompt") or row.get("context") or "").strip()
        reply = str(row.get("utterance") or "").strip()
        if prompt and reply and prompt != reply:
            return [(prompt, reply)]
        return []

    if eff_adapter == "blended_skill_talk":
        prev = _normalize_utterance_list(row.get("previous_utterance"))
        free_msgs = _normalize_utterance_list(row.get("free_messages"))
        guided_msgs = _normalize_utterance_list(row.get("guided_messages"))
        interleaved: list[str] = list(prev)
        max_len = max(len(free_msgs), len(guided_msgs))
        for idx in range(max_len):
            if idx < len(free_msgs):
                interleaved.append(free_msgs[idx])
            if idx < len(guided_msgs):
                interleaved.append(guided_msgs[idx])
        return [(interleaved[i], interleaved[i + 1]) for i in range(len(interleaved) - 1)]

    # Generic dialogue_turns fallback ("turns", "messages", "conversation", "dialog")
    for key in ("turns", "messages", "conversation", "dialog"):
        turns = _normalize_utterance_list(row.get(key))
        if len(turns) >= 2:
            return [(turns[i], turns[i + 1]) for i in range(len(turns) - 1)]

    inp = str(row.get("input") or row.get("prompt") or "").strip()
    out = str(row.get("response") or row.get("reply") or "").strip()
    if inp and out:
        return [(inp, out)]
    return []


class DialogueConstructionInducer:
    """Word-blind bottom-up conversational inducer over raw dialogue streams."""

    def __init__(
        self,
        *,
        graph: Any,
        workspace: Any | None = None,
        tiered_workspace: Any | None = None,
    ) -> None:
        self._engine = PragmaticDialogueEngine(
            graph=graph,
            workspace=workspace,
            tiered_workspace=tiered_workspace,
        )

    def induce_from_rows(
        self,
        rows: Iterable[Mapping[str, Any]],
        *,
        adapter: str | None = "dialogue_turns",
        language: str = "en",
        tenant_id: str = "default",
        pragmatic_act: str = "induced_exchange",
        min_support: int = 2,
        max_pairs: int = 10_000,
        max_tokens_per_turn: int = 24,
    ) -> DialogueInductionStats:
        """Scan dialogue rows, anti-unify turn pairs, and commit ConstructionNodes + Skills."""
        dialogues_scanned = 0
        collected_pairs: list[tuple[str, str]] = []

        for row in rows:
            dialogues_scanned += 1
            for inp, rep in extract_turn_pairs(row, adapter=adapter):
                inp_toks = inp.split()
                rep_toks = rep.split()
                if not (1 <= len(inp_toks) <= max_tokens_per_turn):
                    continue
                if not (1 <= len(rep_toks) <= max_tokens_per_turn * 2):
                    continue
                collected_pairs.append((inp, rep))
                if len(collected_pairs) >= max_pairs:
                    break
            if len(collected_pairs) >= max_pairs:
                break

        induced = self._engine.observe_examples_and_induce(
            collected_pairs,
            language=language,
            pragmatic_act=pragmatic_act,
            tenant_id=tenant_id,
            author="offline_dialogue_inducer",
            min_support=min_support,
        )
        return DialogueInductionStats(
            dialogues_scanned=dialogues_scanned,
            turn_pairs_extracted=len(collected_pairs),
            constructions_induced=len(induced),
            skills_committed=len(induced),
            language=language,
            tenant_id=tenant_id,
        )
