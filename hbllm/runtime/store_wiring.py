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
