"""B8 regression: NODE_MODIFIED with 'changes' replays to the same content hash."""

from __future__ import annotations

import time

from hbllm.hcir.graph import CognitiveGraph
from hbllm.hcir.nodes import ConceptNode
from hbllm.hcir.snapshot import apply_event_to_graph
from hbllm.hcir.stores import EventType, GraphEvent


def test_node_modified_changes_replay_matches_live_hash() -> None:
    node = ConceptNode(id="c1", label="concept", properties={"a": 1})
    live = CognitiveGraph(enable_native_substrate=False)
    live.add_node(node)
    updated = node.model_copy(update={"properties": {"a": 1, "b": 2}, "label": "renamed"})
    live.upsert_node(updated)

    replay = CognitiveGraph(enable_native_substrate=False)
    apply_event_to_graph(
        replay,
        GraphEvent(
            sequence=1,
            event_type=EventType.NODE_ADDED,
            timestamp=time.time(),
            author="t",
            data={"node_id": node.id, "node_data": node.model_dump()},
        ),
    )
    apply_event_to_graph(
        replay,
        GraphEvent(
            sequence=2,
            event_type=EventType.NODE_MODIFIED,
            timestamp=time.time(),
            author="t",
            data={
                "node_id": node.id,
                "changes": {"label": "renamed", "properties": {"b": 2}},
            },
        ),
    )
    assert replay.get_node("c1").label == "renamed"
    assert replay.get_node("c1").properties == {"a": 1, "b": 2}
    assert replay.content_hash() == live.content_hash()
