"""Persistent event & span store resolution helpers for `hbllm.runtime.bootstrap`."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def open_runtime_stores(
    memory_dir: Path | str | None | object,
    *,
    default_dir_marker: object,
    world_id: str,
    tenant_id: str | None,
    max_events_per_store: int | None,
    postgres_dsn: str | None,
    postgres_connection: Any | None,
    synchronous_full: bool = True,
) -> tuple[Any | None, Any | None, Path | None]:
    """Open configured persistent event & span stores for a `CognitiveSystem`.

    Returns ``(persistent_store, span_store, span_store_db_path)``.
    """
    resolved_mem_dir: Path | None = None
    if memory_dir is default_dir_marker:
        resolved_mem_dir = Path.home() / ".hbllm" / "worlds" / world_id
    elif memory_dir is not None:
        resolved_mem_dir = Path(str(memory_dir))

    use_postgres = postgres_connection is not None or bool(postgres_dsn and postgres_dsn.strip())
    if use_postgres:
        from hbllm.hcir.stores import PostgresEventStore, PostgresSpanStore

        dsn_arg = postgres_dsn.strip() if postgres_dsn else None
        persistent_store = PostgresEventStore(
            dsn=dsn_arg,
            connection=postgres_connection,
            max_events=max_events_per_store,
            tenant_id=tenant_id,
        )
        pg_span_store = PostgresSpanStore(
            dsn=dsn_arg,
            connection=postgres_connection,
        )
        return persistent_store, pg_span_store, None

    if resolved_mem_dir is not None:
        from hbllm.hcir.stores.span_store import SQLiteSpanStore
        from hbllm.hcir.stores.sqlite_event_store import SQLiteEventStore

        resolved_mem_dir.mkdir(parents=True, exist_ok=True)
        sqlite_store = SQLiteEventStore(
            resolved_mem_dir / "persistent.db",
            max_events=max_events_per_store,
            synchronous_full=synchronous_full,
            tenant_id=tenant_id,
        )
        spans_path = resolved_mem_dir / "spans.db"
        local_span_store = (
            None if synchronous_full else SQLiteSpanStore(spans_path, profile="bulk_training")
        )
        return sqlite_store, local_span_store, spans_path

    return None, None, None


def flush_persistent_stores(tiered_workspace: Any, engine: Any) -> int:
    """Persist engine knowledge and promote brain-tier nodes into durable storage."""
    if tiered_workspace is None:
        return 0
    from hbllm.hcir.stores import InMemoryEventStore

    p_ws = getattr(tiered_workspace, "persistent", None)
    if p_ws is None or isinstance(getattr(p_ws, "event_store", None), InMemoryEventStore):
        return 0
    count = 0
    persist_fn = getattr(engine, "persist_to_workspace", None)
    if callable(persist_fn):
        count += int(persist_fn() or 0)
    node_ids = [n.id for n in tiered_workspace.brain.graph.all_nodes()]
    if node_ids:
        count += int(
            tiered_workspace.promote_batch(
                node_ids, tiered_workspace.brain.tier, tiered_workspace.persistent.tier
            )
        )
    return count


def close_runtime_stores(
    tiered_workspace: Any, engine: Any, services: Any, *, log: Any = None
) -> None:
    """Flush persistent knowledge and close backing stores safely."""
    try:
        flush_persistent_stores(tiered_workspace, engine)
    except Exception as exc:
        if log is not None:
            log.warning("CognitiveSystem.close: flush_persistent failed: %s", exc)
    p_ws = getattr(tiered_workspace, "persistent", None)
    ont = getattr(services, "ontology_store", None) or services.extensions.get("ontology_store")
    stores = (
        ("persistent store", getattr(p_ws, "event_store", None)),
        ("ontology store", ont),
        ("span store", getattr(services, "span_store", None)),
        ("hybrid span index", getattr(services, "hybrid_span_index", None)),
    )
    for label, store_obj in stores:
        close_fn = getattr(store_obj, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception as exc:
                if log is not None:
                    log.warning("CognitiveSystem.close: %s close failed: %s", label, exc)
