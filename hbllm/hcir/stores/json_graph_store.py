"""JSON File-Backed Graph Store — HCIR Persistent Knowledge Storage.

Implements IGraphStore using atomic JSON file serialization.
Allows the CognitiveGraph (SkillNode, EpisodeNode, LearnedRuleNode, ProcedureNode)
to persist across process restarts, multi-stage runs, and distributed environments.
"""

from __future__ import annotations

import errno
import hashlib
import json
import logging
import os
import uuid
from pathlib import Path
from typing import Any

from hbllm.hcir.graph import CognitiveGraph, HCIREdge, HCIRNode
from hbllm.hcir.stores import IGraphStore

logger = logging.getLogger("json_graph_store")


def _compute_snapshot_digest(nodes: list[Any], edges: list[Any]) -> str:
    canonical = json.dumps(
        {"nodes": nodes, "edges": edges}, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class JsonFileGraphStore(IGraphStore):
    """File-backed JSON store for CognitiveGraph with atomic write semantics."""

    def __init__(
        self,
        file_path: str | Path,
        auto_save: bool = True,
        *,
        allow_legacy_unversioned: bool = False,
    ) -> None:
        self.file_path = Path(file_path).resolve()
        self.auto_save = auto_save
        self.allow_legacy_unversioned = allow_legacy_unversioned
        self._cached_graph: CognitiveGraph | None = None
        # Ensure parent directory exists
        self.file_path.parent.mkdir(parents=True, exist_ok=True)

    def save_graph(self, graph: CognitiveGraph) -> None:
        """Persist the full graph state with schema digest atomically."""
        raw_data = graph.to_dict()
        nodes = list(raw_data.get("nodes", []))
        edges = list(raw_data.get("edges", []))
        data: dict[str, Any] = {
            "schema_version": 1,
            "nodes": nodes,
            "edges": edges,
            "content_sha256": _compute_snapshot_digest(nodes, edges),
        }

        temp_path = self.file_path.with_name(
            f"{self.file_path.stem}_{os.getpid()}_{uuid.uuid4().hex[:6]}.tmp"
        )
        try:
            with open(temp_path, "w", encoding="utf-8") as f:
                json.dump(data, f, separators=(",", ":"), ensure_ascii=False)
                f.flush()
                os.fsync(f.fileno())
            os.replace(temp_path, self.file_path)
            # File on disk is committed at this point; bind cache before dir metadata sync.
            self._cached_graph = graph
            self._fsync_parent_dir()
            logger.debug(f"Saved {len(list(graph.all_nodes()))} nodes to {self.file_path}")
        except Exception as e:
            if temp_path.exists():
                try:
                    temp_path.unlink()
                except OSError as unlink_err:
                    logger.debug("Failed to unlink temp graph file %s: %s", temp_path, unlink_err)
            logger.error(f"Failed to save CognitiveGraph to {self.file_path}: {e}")
            raise

    def _fsync_parent_dir(self) -> None:
        """Flush directory entry durability metadata after atomic replace."""
        o_rdonly = getattr(os, "O_RDONLY", 0)
        try:
            dir_fd = os.open(str(self.file_path.parent), o_rdonly)
        except OSError as open_err:
            if open_err.errno in {errno.EINVAL, errno.ENOTSUP, errno.EACCES, errno.EISDIR}:
                logger.debug(
                    "Directory open for fsync not supported on %s: %s",
                    self.file_path.parent,
                    open_err,
                )
                return
            raise
        try:
            os.fsync(dir_fd)
        except OSError as sync_err:
            if sync_err.errno in {errno.EINVAL, errno.EBADF, errno.ENOTSUP}:
                logger.debug(
                    "Directory fsync not supported on %s: %s", self.file_path.parent, sync_err
                )
            else:
                raise
        finally:
            os.close(dir_fd)

    def load_graph(self) -> CognitiveGraph:
        """Load CognitiveGraph from JSON file. Returns empty graph only if file doesn't exist."""
        if not self.file_path.exists():
            logger.debug(f"Graph file {self.file_path} not found. Initializing empty graph.")
            graph = CognitiveGraph()
            self._cached_graph = graph
            return graph

        with open(self.file_path, encoding="utf-8") as f:
            data: Any = json.load(f)
        if not isinstance(data, dict):
            raise ValueError(
                f"Corrupted CognitiveGraph JSON root in {self.file_path}: expected dict"
            )
        nodes = data.get("nodes")
        edges = data.get("edges")
        if not isinstance(nodes, list) or not isinstance(edges, list):
            raise ValueError(
                f"Corrupted CognitiveGraph schema in {self.file_path}: 'nodes' and 'edges' lists required"
            )
        if "schema_version" in data:
            ver = data.get("schema_version")
            if isinstance(ver, bool) or ver != 1:
                raise ValueError(
                    f"Unsupported CognitiveGraph schema_version {ver!r} in {self.file_path}"
                )
            recorded_digest = data.get("content_sha256")
            if not isinstance(recorded_digest, str) or not recorded_digest:
                raise ValueError(
                    f"Versioned CognitiveGraph snapshot missing required content_sha256 in {self.file_path}"
                )
            expected_digest = _compute_snapshot_digest(nodes, edges)
            if recorded_digest != expected_digest:
                raise ValueError(
                    f"Corrupted CognitiveGraph snapshot digest mismatch in {self.file_path}"
                )
        else:
            if not self.allow_legacy_unversioned:
                raise ValueError(
                    f"Unversioned CognitiveGraph snapshot in {self.file_path} rejected (schema_version required)"
                )
            recorded_digest = data.get("content_sha256")
            if recorded_digest is not None:
                expected_digest = _compute_snapshot_digest(nodes, edges)
                if not isinstance(recorded_digest, str) or recorded_digest != expected_digest:
                    raise ValueError(
                        f"Corrupted CognitiveGraph snapshot digest mismatch in {self.file_path}"
                    )

        graph = CognitiveGraph.from_dict(data)
        for edge in graph.all_edges():
            for endpoint in (*edge.sources, *edge.targets):
                if graph.get_node(endpoint) is None:
                    raise ValueError(
                        f"Corrupted CognitiveGraph in {self.file_path}: edge '{edge.id}' references missing node '{endpoint}'"
                    )
        self._cached_graph = graph
        logger.debug(f"Loaded {len(list(graph.all_nodes()))} nodes from {self.file_path}")
        return graph

    def _current_graph(self) -> CognitiveGraph:
        if self._cached_graph is None:
            self._cached_graph = self.load_graph()
        return self._cached_graph

    def _commit_staged(self, staged: CognitiveGraph) -> None:
        if self.auto_save:
            self.save_graph(staged)
        else:
            self._cached_graph = staged

    def save_node(self, node: HCIRNode) -> None:
        """Upsert a single node by staging and atomically committing."""
        staged = CognitiveGraph.from_dict(self._current_graph().to_dict())
        staged.add_node(node)
        self._commit_staged(staged)

    def save_edge(self, edge: HCIREdge) -> None:
        """Upsert a single edge by staging and atomically committing."""
        staged = CognitiveGraph.from_dict(self._current_graph().to_dict())
        staged.add_edge(edge)
        self._commit_staged(staged)

    def delete_node(self, node_id: str) -> None:
        """Delete a node by staging and atomically committing."""
        staged = CognitiveGraph.from_dict(self._current_graph().to_dict())
        staged.remove_node(node_id)
        self._commit_staged(staged)

    def delete_edge(self, edge_id: str) -> None:
        """Delete an edge by staging and atomically committing."""
        staged = CognitiveGraph.from_dict(self._current_graph().to_dict())
        staged.remove_edge(edge_id)
        self._commit_staged(staged)
