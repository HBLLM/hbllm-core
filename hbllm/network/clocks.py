from __future__ import annotations

from collections.abc import Mapping

_MAX_CLOCK_NODES = 4096


def _canonicalize_counters(
    counters: Mapping[str, int] | None,
    default_node: str,
) -> dict[str, int]:
    if counters is None:
        return {default_node: 0}
    if len(counters) > _MAX_CLOCK_NODES:
        raise ValueError(f"VectorClock node count exceeds limit ({_MAX_CLOCK_NODES})")
    cleaned: dict[str, int] = {}
    for k, v in counters.items():
        if not isinstance(k, str) or not k:
            raise ValueError("VectorClock node ID must be a non-empty string")
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            raise ValueError(f"VectorClock counter for '{k}' must be a non-negative int, got {v!r}")
        cleaned[k] = v
    return cleaned


class VectorClock:
    """
    Implements a simple Vector Clock for causal ordering in distributed HBLLM.
    Each node tracks the 'logical time' of all other nodes it interacts with.
    """

    def __init__(self, node_id: str, counters: dict[str, int] | None = None):
        self.node_id = node_id
        self.counters = _canonicalize_counters(counters, node_id)

    def increment(self) -> None:
        """Increment the local counter."""
        if self.node_id not in self.counters and len(self.counters) >= _MAX_CLOCK_NODES:
            raise ValueError(f"VectorClock node count exceeds limit ({_MAX_CLOCK_NODES})")
        self.counters[self.node_id] = self.counters.get(self.node_id, 0) + 1

    def update(self, other: VectorClock) -> None:
        """Merge another vector clock into this one (Max of all counters)."""
        for node_id, count in other.counters.items():
            if node_id not in self.counters and len(self.counters) >= _MAX_CLOCK_NODES:
                raise ValueError(f"VectorClock node count exceeds limit ({_MAX_CLOCK_NODES})")
            self.counters[node_id] = max(self.counters.get(node_id, 0), count)

    def compare(self, other: VectorClock) -> str:
        """
        Compare this clock with another.
        Returns: 'before', 'after', 'concurrent', or 'equal'.
        """
        greater = False
        less = False

        all_nodes = set(self.counters.keys()) | set(other.counters.keys())
        for node_id in all_nodes:
            c1 = self.counters.get(node_id, 0)
            c2 = other.counters.get(node_id, 0)
            if c1 > c2:
                greater = True
            if c1 < c2:
                less = True

        if not greater and not less:
            return "equal"
        if greater and not less:
            return "after"
        if less and not greater:
            return "before"
        return "concurrent"

    def to_dict(self) -> dict[str, int]:
        return dict(self.counters)

    @classmethod
    def from_dict(cls, node_id: str, data: dict[str, int]) -> VectorClock:
        return cls(node_id, dict(data))
