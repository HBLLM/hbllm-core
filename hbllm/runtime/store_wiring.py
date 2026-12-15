"""Persistent event & span store resolution helpers for `hbllm.runtime.bootstrap`."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from collections.abc import Callable, Mapping, Sequence
from contextlib import closing
from pathlib import Path
from typing import Any
from urllib.parse import quote


def legacy_sanitized_tenant_name(tenant_id: str) -> str:
    """Return the pre-f12538b sanitized directory name for ``tenant_id``."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", str(tenant_id))


def tenant_learning_scope_dir(base_learning_dir: Path, tenant_id: str) -> Path:
    """Return the collision-free tenant-scoped learning ledger directory."""
    tid_str = str(tenant_id)
    encoded = quote(tid_str, safe="-_.~")
    digest8 = hashlib.sha256(tid_str.encode("utf-8")).hexdigest()[:8]
    return Path(base_learning_dir) / "tenants" / f"{encoded}__{digest8}"


def assert_no_unmigrated_legacy_learning_dir(base_learning_dir: Path, tenant_id: str) -> None:
    """Fail closed at boot if an unmigrated legacy tenant directory or partial staging exists."""
    tenants_root = Path(base_learning_dir) / "tenants"
    if not tenants_root.exists():
        return
    scope_dir = tenant_learning_scope_dir(base_learning_dir, tenant_id)
    staging_dir = tenants_root / f".staging_{scope_dir.name}"
    if staging_dir.exists():
        raise RuntimeError(
            f"Incomplete tenant learning migration staging '{staging_dir}' detected for '{tenant_id}'; "
            "complete or roll back offline migration before boot."
        )
    legacy_name = legacy_sanitized_tenant_name(tenant_id)
    legacy_dir = tenants_root / legacy_name
    quarantine_dir = tenants_root / "_quarantine" / legacy_name
    if quarantine_dir.exists():
        raise RuntimeError(
            f"Quarantined ambiguous legacy tenant directory '{quarantine_dir}' affects '{tenant_id}'; "
            "operator resolution required before boot."
        )
    if legacy_dir != scope_dir and legacy_dir.is_dir():
        has_db = any(
            (legacy_dir / fname).exists()
            for fname in ("option_dedup.db", "library_learner_inbox.db")
        )
        if has_db:
            raise RuntimeError(
                f"Unmigrated legacy tenant learning directory '{legacy_dir}' detected for '{tenant_id}'; "
                "run offline tenant-authoritative migration before boot."
            )


def _inspect_learning_db_counts(
    db_path: Path, tables: tuple[str, ...]
) -> tuple[dict[str, int], set[str]]:
    """Inspect SQLite integrity, row counts, and distinct tenant_id values using sanctioned profile opener."""
    from hbllm.persistence.sqlite_profiles import open_connection

    counts: dict[str, int] = {}
    tenants_found: set[str] = set()
    with closing(open_connection(str(db_path), profile="default")) as conn:
        ic = conn.execute("PRAGMA integrity_check").fetchone()
        if not ic or str(ic[0]).lower() != "ok":
            raise RuntimeError(f"SQLite integrity check failed for {db_path}: {ic}")
        existing_tables = {
            str(r[0])
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        for tbl in tables:
            if tbl not in existing_tables:
                continue
            counts[tbl] = int(conn.execute(f'SELECT COUNT(*) FROM "{tbl}"').fetchone()[0])
            cols = {str(r[1]) for r in conn.execute(f'PRAGMA table_info("{tbl}")').fetchall()}
            if "tenant_id" in cols:
                for row in conn.execute(
                    f'SELECT DISTINCT tenant_id FROM "{tbl}" WHERE tenant_id != ""'
                ).fetchall():
                    if row[0]:
                        tenants_found.add(str(row[0]))
    return counts, tenants_found


def _backup_sqlite_file(src: Path, dst: Path) -> None:
    """Copy a SQLite DB cleanly via sqlite3 online backup API without losing WAL transactions."""
    from hbllm.persistence.sqlite_profiles import open_connection

    dst.parent.mkdir(parents=True, exist_ok=True)
    with (
        closing(open_connection(str(src), profile="default")) as src_conn,
        closing(open_connection(str(dst), profile="default")) as dst_conn,
    ):
        src_conn.backup(dst_conn)


def migrate_legacy_tenant_learning_ledgers(
    base_learning_dir: Path | str,
    *,
    authorized_tenants: Sequence[str],
    tenant_mapping: Mapping[str, str] | None = None,
    phase_hook: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Offline, idempotent, fail-closed migration from legacy sanitized tenant ledger directories.

    Quarantines ambiguous/colliding directories, copies SQLite DBs via online backup,
    verifies integrity & row counts before atomic activation, preserves legacy backups for
    rollback, and cleans up partial staging on failure.
    """
    base_dir = Path(base_learning_dir)
    tenants_root = base_dir / "tenants"
    result: dict[str, Any] = {"migrated": [], "skipped": [], "quarantined": []}
    if not tenants_root.is_dir():
        return result

    db_specs: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("option_dedup.db", ("option_receipt_dedup", "option_learning_outbox")),
        (
            "library_learner_inbox.db",
            ("learner_wake_inbox", "learner_consolidated_traces"),
        ),
    )

    by_legacy: dict[str, list[str]] = {}
    for t in authorized_tenants:
        t_str = str(t)
        by_legacy.setdefault(legacy_sanitized_tenant_name(t_str), []).append(t_str)

    explicit_map = {str(k): str(v) for k, v in (tenant_mapping or {}).items()}
    hex8_suffix_re = re.compile(r"__[0-9a-f]{8}$")

    for entry in sorted(tenants_root.iterdir(), key=lambda p: p.name):
        if not entry.is_dir() or entry.name.startswith(".") or entry.name == "_quarantine":
            continue
        if hex8_suffix_re.search(entry.name):
            mf_path = entry / ".migration_manifest.json"
            if mf_path.is_file():
                mf = json.loads(mf_path.read_text(encoding="utf-8"))
                mf_tid = str(mf.get("tenant_id", ""))
                if (
                    mf.get("status") == "active"
                    and mf_tid
                    and mf_tid in {str(t) for t in authorized_tenants}
                ):
                    result["skipped"].append(mf_tid)
            continue
        present_dbs = [fname for fname, _ in db_specs if (entry / fname).is_file()]
        if not present_dbs:
            continue

        target_tenant: str | None = explicit_map.get(entry.name)
        db_tenants_all: set[str] = set()
        for fname, tbls in db_specs:
            p = entry / fname
            if p.is_file():
                _, found = _inspect_learning_db_counts(p, tbls)
                db_tenants_all.update(found)

        cands = list(dict.fromkeys(by_legacy.get(entry.name, ())))
        if target_tenant is None:
            if len(cands) == 1 and (not db_tenants_all or db_tenants_all == {cands[0]}):
                target_tenant = cands[0]
            else:
                q_dir = tenants_root / "_quarantine" / entry.name
                q_dir.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(entry), str(q_dir))
                (q_dir / ".quarantine_reason.txt").write_text(
                    json.dumps(
                        {
                            "legacy_dir": entry.name,
                            "candidates": cands,
                            "db_tenants_observed": sorted(db_tenants_all),
                        },
                        sort_keys=True,
                    ),
                    encoding="utf-8",
                )
                result["quarantined"].append(entry.name)
                continue

        if db_tenants_all and db_tenants_all != {target_tenant}:
            raise RuntimeError(
                f"Legacy directory '{entry}' contains rows for {sorted(db_tenants_all)}, "
                f"conflicting with authorized tenant '{target_tenant}'"
            )

        scope_dir = tenant_learning_scope_dir(base_dir, target_tenant)
        manifest_path = scope_dir / ".migration_manifest.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("tenant_id") == target_tenant and manifest.get("status") == "active":
                result["skipped"].append(target_tenant)
                continue

        if scope_dir.exists() and any((scope_dir / f).exists() for f, _ in db_specs):
            raise RuntimeError(
                f"Refusing migration for '{target_tenant}': conflicting active destination '{scope_dir}' already exists"
            )

        staging_dir = tenants_root / f".staging_{scope_dir.name}"
        if staging_dir.exists():
            shutil.rmtree(staging_dir)
        staging_dir.mkdir(parents=True, exist_ok=True)
        try:
            legacy_counts: dict[str, dict[str, int]] = {}
            for fname, tbls in db_specs:
                src_db = entry / fname
                if not src_db.is_file():
                    continue
                cnt, _ = _inspect_learning_db_counts(src_db, tbls)
                legacy_counts[fname] = cnt
                _backup_sqlite_file(src_db, staging_dir / fname)

            if phase_hook is not None:
                phase_hook("after_copy")

            for fname, tbls in db_specs:
                dst_db = staging_dir / fname
                if not dst_db.is_file():
                    continue
                cnt_dst, _ = _inspect_learning_db_counts(dst_db, tbls)
                if cnt_dst != legacy_counts.get(fname, {}):
                    raise RuntimeError(
                        f"Verification count mismatch for {fname}: {cnt_dst} != {legacy_counts.get(fname)}"
                    )

            (staging_dir / ".migration_manifest.json").write_text(
                json.dumps(
                    {
                        "tenant_id": target_tenant,
                        "legacy_dir": entry.name,
                        "counts": legacy_counts,
                        "status": "active",
                    },
                    sort_keys=True,
                ),
                encoding="utf-8",
            )
            if phase_hook is not None:
                phase_hook("after_verify")

            backup_dir = tenants_root / ".backup_legacy" / f"{entry.name}__{scope_dir.name}"
            backup_dir.parent.mkdir(parents=True, exist_ok=True)
            if backup_dir.exists():
                shutil.rmtree(backup_dir)
            os.replace(str(entry), str(backup_dir))
            try:
                if scope_dir.exists():
                    scope_dir.rmdir()
                os.replace(str(staging_dir), str(scope_dir))
            except Exception:
                # Roll back legacy directory atomically if activation fails
                if not entry.exists() and backup_dir.exists():
                    os.replace(str(backup_dir), str(entry))
                raise
            result["migrated"].append(target_tenant)
        except Exception:
            if staging_dir.exists():
                shutil.rmtree(staging_dir)
            raise

    return result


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
