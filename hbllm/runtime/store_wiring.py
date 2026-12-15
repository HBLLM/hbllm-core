"""Persistent event & span store resolution helpers for `hbllm.runtime.bootstrap`."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def resolve_learning_storage(
    memory_dir: Path | str | None | object,
    *,
    default_dir_marker: object,
    world_id: str,
    postgres_dsn: str | None,
    postgres_connection: Any | None,
) -> tuple[Path | None, bool, bool]:
    """Resolve persistent learning directory independently of span storage.

    Returns ``(learning_dir, durable_learning_required, durable_learning_available)``.
    In PostgreSQL deployments, receipt-backed durable learning fails closed unless
    dedicated shared durable learning storage is configured (avoiding unshared local SQLite).
    """
    use_postgres = postgres_connection is not None or bool(postgres_dsn and postgres_dsn.strip())
    if use_postgres:
        return None, True, False
    if memory_dir is default_dir_marker:
        return Path.home() / ".hbllm" / "worlds" / world_id, True, True
    if memory_dir is not None:
        return Path(str(memory_dir)), True, True
    return None, False, False


def learning_storage_kwargs(cfg: Any, default_dir_marker: object) -> dict[str, Any]:
    """Return compact `KernelServices.create_default` kwargs for learning durability."""
    learning_dir, req, avail = resolve_learning_storage(
        cfg.memory_dir,
        default_dir_marker=default_dir_marker,
        world_id=cfg.world_id,
        postgres_dsn=cfg.postgres_dsn,
        postgres_connection=cfg.postgres_connection,
    )
    return {
        "learning_db_dir": learning_dir,
        "durable_learning_required": req,
        "durable_learning_available": avail,
    }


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


def hydrate_and_recover_runtime(
    tiered_workspace: Any,
    engine: Any,
    services: Any,
    *,
    tenant_id: str | None = None,
    log: Any = None,
) -> dict[str, int]:
    """Reconcile interrupted tier transfers and durable option-discovery outbox at boot."""
    tiers_reconciled = 0
    if tiered_workspace is not None and hasattr(tiered_workspace, "reconcile_pending_transfers"):
        tiers_reconciled = int(tiered_workspace.reconcile_pending_transfers() or 0)
    learner = getattr(engine, "library_learner", None)
    wk = getattr(services, "world_kernel", None) if services is not None else None
    opt_disc = getattr(wk, "option_discovery", None) if wk is not None else None
    outbox_recovered = 0
    if opt_disc is not None and learner is not None and hasattr(opt_disc, "recover_pending_outbox"):
        outcomes = opt_disc.recover_pending_outbox(learner, tenant_id=tenant_id)
        outbox_recovered = sum(1 for o in outcomes if getattr(o, "accepted", False))
    if log is not None and (tiers_reconciled or outbox_recovered):
        log.info(
            "Startup recovery reconciled %d tier transfer(s) and %d pending learning intent(s)",
            tiers_reconciled,
            outbox_recovered,
        )
    return {
        "tiers_reconciled": tiers_reconciled,
        "outbox_recovered": outbox_recovered,
    }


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


def _skill_canonical_id(node: Any) -> str:
    props = getattr(node, "properties", None)
    if isinstance(props, dict) and props.get("canonical_skill_id"):
        return str(props["canonical_skill_id"])
    return str(getattr(node, "id", ""))


def _has_executable_bytecode(node: Any) -> bool:
    stream = getattr(node, "bytecode_stream", None)
    if isinstance(stream, dict):
        return bool(stream.get("instructions"))
    instructions = getattr(stream, "instructions", None)
    return bool(instructions)


def summarize_skill_inventory(source: Any) -> dict[str, int]:
    """Summarize active executable skills separately from candidates, archived, and broken skills."""
    zero = {
        "active_executable": 0,
        "durable_executable": 0,
        "persisted_durable": 0,
        "ephemeral_executable": 0,
        "candidate_count": 0,
        "archived_count": 0,
        "broken_dependency_count": 0,
    }
    if source is None:
        return zero

    from hbllm.hcir.nodes import compute_executable_skill_closure

    tiered = getattr(source, "tiered_workspace", None)
    engine = getattr(source, "engine", source)

    active_nodes: dict[str, Any] = {}
    node_tiers: dict[str, set[str]] = {}
    archived_ids: set[str] = set()
    archived_canon_ids: set[str] = set()
    candidate_ids: set[str] = set()

    if tiered is not None:
        tier_pairs = (
            ("persistent", tiered.persistent),
            ("brain", tiered.brain),
            ("working_state", tiered.working_state),
        )
        for tier_name, tier_ws in tier_pairs:
            for node in tier_ws.graph.all_nodes():
                if str(getattr(node, "node_type", "")) != "skill":
                    continue
                nid = str(getattr(node, "id", ""))
                cid = _skill_canonical_id(node)
                lc = getattr(node, "lifecycle", None)
                lc_val = str(getattr(lc, "value", lc) or "").lower()
                if lc_val == "archived":
                    archived_ids.add(nid)
                    archived_ids.add(cid)
                    archived_canon_ids.add(cid)
                    active_nodes.pop(nid, None)
                    continue
                if lc_val == "active" and _has_executable_bytecode(node):
                    node_tiers.setdefault(cid, set()).add(tier_name)
                    if nid not in active_nodes:
                        active_nodes[nid] = node
                else:
                    candidate_ids.add(cid)

    closed_valid, broken_ids = compute_executable_skill_closure(
        active_nodes,
        archived_ids=archived_ids,
    )
    valid_canon_ids = {_skill_canonical_id(sk) for sk in closed_valid.values()}
    durable_canon_ids = {
        cid
        for cid in valid_canon_ids
        if ("persistent" in node_tiers.get(cid, ()) or "brain" in node_tiers.get(cid, ()))
    }
    persisted_canon_ids = {
        cid for cid in valid_canon_ids if "persistent" in node_tiers.get(cid, ())
    }
    broken_canon_ids = {
        _skill_canonical_id(active_nodes[bid]) for bid in broken_ids if bid in active_nodes
    }

    learner = getattr(engine, "library_learner", None)
    if learner is not None:
        raw_candidates = getattr(learner, "candidates", None) or {}
        for cid in raw_candidates:
            if str(cid) not in valid_canon_ids and str(cid) not in archived_ids:
                candidate_ids.add(str(cid))
    opt_eng = getattr(engine, "option_discovery", None)
    if opt_eng is not None:
        for oid in getattr(opt_eng, "discovered_options", None) or {}:
            if str(oid) not in valid_canon_ids and str(oid) not in archived_ids:
                candidate_ids.add(str(oid))

    return {
        "active_executable": len(valid_canon_ids),
        "durable_executable": len(durable_canon_ids),
        "persisted_durable": len(persisted_canon_ids),
        "ephemeral_executable": len(valid_canon_ids - durable_canon_ids),
        "candidate_count": len(candidate_ids - valid_canon_ids - archived_ids),
        "archived_count": len(archived_canon_ids - valid_canon_ids),
        "broken_dependency_count": len(broken_canon_ids),
    }


def count_consolidated_skills(source: Any) -> int:
    """Count distinct dependency-valid ACTIVE executable skills across workspace tiers."""
    return int(summarize_skill_inventory(source)["active_executable"])
