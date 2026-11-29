"""Minimal domain-blind episodic transition records and trajectory compression."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from hbllm.hcir.nodes import EpisodeNode
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.world.percept import TerminalSignal


@dataclass
class EpisodicTransition:
    """Single step `(state_sig, action_id, params) -> next_state_sig` in an episode."""

    step_index: int
    action_id: Any
    action_data: dict[str, Any] | None = None
    state_sig: bytes | str = b""
    next_state_sig: bytes | str = b""
    changed_count: int = 0
    reward: float = 0.0
    is_success: bool = False
    is_failure: bool = False
    terminal: TerminalSignal | None = None
    avatar_pos: tuple[int, int] | None = None


@dataclass
class ProceduralMacro:
    """Replayable compressed action sequence consolidated from winning experience."""

    macro_id: str
    action_sequence: list[Any]
    action_data_sequence: list[dict[str, Any] | None] = field(default_factory=list)
    compressed_action_sequence: list[Any] = field(default_factory=list)
    compressed_action_data_sequence: list[dict[str, Any] | None] = field(default_factory=list)
    available_actions: set[Any] = field(default_factory=set)
    context_epoch: int = 0
    context_id: str = ""
    num_steps: int = 0
    confidence: float = 1.0

    def get_execution_sequence(self) -> tuple[list[Any], list[dict[str, Any] | None]]:
        if self.compressed_action_sequence:
            return list(self.compressed_action_sequence), list(self.compressed_action_data_sequence)
        return list(self.action_sequence), list(self.action_data_sequence)


@dataclass
class ReplayCreditAssignment:
    """Summary of credit assignment across an episodic trace."""

    total_transitions: int = 0
    credit_updates: dict[str, float] = field(default_factory=dict)


@dataclass
class TDReplaySummary:
    """Minimal summary for episodic replay diagnostics."""

    episodes_replayed: int = 0
    mean_td_error: float = 0.0
    q_updates: int = 0

    def to_transaction_operations(self) -> list[TransactionOperation]:
        node = EpisodeNode(
            id="td_replay_summary",
            properties={
                "episodes_replayed": self.episodes_replayed,
                "mean_td_error": self.mean_td_error,
                "q_updates": self.q_updates,
            },
        )
        return [
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE,
                node_id=node.id,
                node_data=node.model_dump(mode="json"),
            )
        ]


def compress_action_trajectory(
    winning_trajectory: Sequence[EpisodicTransition],
) -> tuple[list[Any], list[dict[str, Any] | None]]:
    """Strip zero-mutation cyclic loops from a trajectory without domain assumptions."""
    valid = [t for t in winning_trajectory if getattr(t, "action_id", None) is not None]
    if not valid:
        return [], []
    actions = [t.action_id for t in valid]
    data = [getattr(t, "action_data", None) for t in valid]
    sigs = [getattr(t, "state_sig", None) or getattr(t, "avatar_pos", None) for t in valid]
    mutations = [
        bool(getattr(t, "is_success", False) or getattr(t, "changed_count", 0) > 0) for t in valid
    ]

    keep = [True] * len(valid)
    i = 0
    while i < len(valid):
        if not sigs[i] or not keep[i]:
            i += 1
            continue
        latest_j = None
        for j in range(len(valid) - 1, i, -1):
            if (
                keep[j]
                and sigs[j] == sigs[i]
                and not any(mutations[k] for k in range(i, j) if keep[k])
            ):
                latest_j = j
                break
        if latest_j is not None and latest_j > i:
            for k in range(i, latest_j):
                keep[k] = False
            i = latest_j
        else:
            i += 1

    comp_acts = [actions[k] for k in range(len(valid)) if keep[k]]
    comp_data = [data[k] for k in range(len(valid)) if keep[k]]
    return (comp_acts or [actions[-1]]), (comp_data or [data[-1]])


__all__ = [
    "EpisodicTransition",
    "ProceduralMacro",
    "ReplayCreditAssignment",
    "TDReplaySummary",
    "compress_action_trajectory",
]
