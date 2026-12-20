"""Tests for SQLiteEventStore full-envelope hashing, compaction anchoring, and synchronous=FULL (H-11)."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

from hbllm.hcir.stores import EventType, GraphEvent
from hbllm.hcir.stores.sqlite_event_store import SQLiteEventStore


def _append_sample_events(
    store: SQLiteEventStore, count: int, *, tenant_id: str | None = None
) -> None:
    eff_tenant = tenant_id or store._tenant_id or "tenant_alpha"
    for seq in range(1, count + 1):
        store.append(
            GraphEvent(
                sequence=seq,
                event_type=EventType.NODE_ADDED,
                timestamp=1700000000.0 + seq,
                author=f"agent_{seq}",
                data={"node_id": f"n_{seq}", "tenant_id": eff_tenant},
            )
        )


def test_full_envelope_tamper_breaks_integrity(tmp_path: Path) -> None:
    db_path = tmp_path / "events.db"
    store = SQLiteEventStore(db_path, synchronous_full=True, tenant_id="tenant_alpha")
    sync_mode = store._conn.execute("PRAGMA synchronous").fetchone()[0]
    assert sync_mode == 2  # SQLite FULL

    _append_sample_events(store, 4)
    assert store.verify_chain_integrity() is True

    for col, val in (
        ("author", "spoofed_author"),
        ("tenant_id", "tenant_beta"),
        ("timestamp", time.time() + 9999.0),
    ):
        tamper_conn = sqlite3.connect(str(db_path))
        try:
            with tamper_conn:
                tamper_conn.execute("BEGIN")
                tamper_conn.execute(f"UPDATE hcir_events SET {col} = ? WHERE sequence = 2", (val,))
            # Re-verify must detect metadata tampering
            assert store.verify_chain_integrity() is False
        finally:
            tamper_conn.close()
        # Restore via fresh store test for subsequent column checks
        db_path = tmp_path / f"events_{col}.db"
        store = SQLiteEventStore(db_path, tenant_id="tenant_alpha")
        _append_sample_events(store, 4)


def test_compaction_anchors_previous_hash(tmp_path: Path) -> None:
    db_path = tmp_path / "compact.db"
    store = SQLiteEventStore(db_path, tenant_id="tenant_comp")
    _append_sample_events(store, 8)

    head_before = store._conn.execute(
        "SELECT content_hash FROM hcir_events ORDER BY sequence ASC"
    ).fetchall()
    removed = store.compact(max_events=4)
    assert removed > 0
    assert store.verify_chain_integrity() is True

    first_row = store._conn.execute(
        "SELECT event_type, previous_hash, data_json FROM hcir_events ORDER BY id ASC LIMIT 1"
    ).fetchone()
    assert str(first_row["event_type"]) == str(EventType.SNAPSHOT_CREATED)
    assert first_row["previous_hash"] != ""
    assert first_row["previous_hash"] in {r["content_hash"] for r in head_before}

    # Tampering with previous_hash anchor breaks integrity
    store._conn.execute(
        "UPDATE hcir_events SET previous_hash = '' WHERE id = (SELECT MIN(id) FROM hcir_events)"
    )
    store._conn.commit()
    assert store.verify_chain_integrity() is False


def test_rust_event_folding_matches_python_compaction(tmp_path: Path) -> None:
    """Rust `fold_events_json_to_checkpoint` preserves add, property-merge, and cascade remove."""
    import json

    import hbllm_hcir_graph

    from hbllm.hcir.graph import HCIREdge
    from hbllm.hcir.nodes import ConceptNode, HCIREdgeType

    db_path = tmp_path / "fold_parity.db"
    store = SQLiteEventStore(db_path, tenant_id="tenant_fold")
    n1 = ConceptNode(id="c1", label="alpha", properties={"k1": "v1", "k2": 2})
    n2 = ConceptNode(id="c2", label="beta")
    e1 = HCIREdge(
        id="e1",
        edge_type=HCIREdgeType.CAUSES,
        sources=["c1"],
        targets=["c2"],
        weight=1.0,
    )
    events = [
        GraphEvent(
            sequence=1,
            event_type=EventType.NODE_ADDED,
            timestamp=10.0,
            author="t",
            data={"node_data": n1.model_dump()},
        ),
        GraphEvent(
            sequence=2,
            event_type=EventType.NODE_ADDED,
            timestamp=11.0,
            author="t",
            data={"node_data": n2.model_dump()},
        ),
        GraphEvent(
            sequence=3,
            event_type=EventType.EDGE_ADDED,
            timestamp=12.0,
            author="t",
            data={"edge_data": e1.model_dump()},
        ),
        GraphEvent(
            sequence=4,
            event_type=EventType.NODE_MODIFIED,
            timestamp=13.0,
            author="t",
            data={"node_id": "c1", "changes": {"properties": {"k2": 99, "k3": "new"}}},
        ),
        GraphEvent(
            sequence=5,
            event_type=EventType.NODE_REMOVED,
            timestamp=14.0,
            author="t",
            data={"node_id": "c2"},
        ),
    ]
    for ev in events:
        store.append(ev)

    removed = store.compact(keep_after_sequence=5)
    assert removed == 4
    ckpt_row = store._conn.execute(
        "SELECT data_json FROM hcir_events ORDER BY sequence ASC LIMIT 1"
    ).fetchone()
    payload = json.loads(ckpt_row["data_json"])
    assert len(payload["nodes"]) == 1
    assert len(payload["edges"]) == 0
    assert payload["nodes"][0]["id"] == "c1"
    assert payload["nodes"][0]["properties"]["k1"] == "v1"
    assert payload["nodes"][0]["properties"]["k2"] == 99
    assert payload["nodes"][0]["properties"]["k3"] == "new"

    direct = json.loads(
        hbllm_hcir_graph.fold_events_json_to_checkpoint(
            [(str(e.event_type), json.dumps(e.data)) for e in events],
            5,
            5,
            "hash0",
        )
    )
    assert direct["nodes"] == payload["nodes"]
    assert direct["edges"] == payload["edges"]
