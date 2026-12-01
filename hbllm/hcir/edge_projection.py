"""Read-only endpoint projection for the HCIR QUERY instruction."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from hbllm.hcir.graph import CognitiveGraph


def project_endpoints(
    graph: CognitiveGraph, anchors: Iterable[str], params: dict[str, Any], tenant: str | None
) -> list[str]:
    direction = params["edge_projection"]
    if direction not in ("incoming", "outgoing"):
        raise ValueError(f"Unknown projection direction {direction!r}")
    incoming = direction == "incoming"
    relation = str(params["match_relation"]).casefold()
    limit = int(params.get("limit", 100))
    results: list[str] = []
    if limit <= 0:
        return results

    def visible(node_id: str) -> bool:
        node = graph.get_node(node_id)
        return node is not None and (tenant is None or node.scope.tenant_id == tenant)

    for anchor in anchors:
        if not visible(anchor):
            continue
        edges = graph.edges_to(anchor) if incoming else graph.edges_from(anchor)
        for edge in edges:
            kind = edge.edge_type.value
            if kind == params.get("exclude_type"):
                continue
            if relation not in (kind, str(edge.properties.get("relation", "")).casefold()):
                continue
            for endpoint in edge.sources if incoming else edge.targets:
                if visible(endpoint):
                    results.append(endpoint)
                    if len(results) >= limit:
                        return results
    return results
