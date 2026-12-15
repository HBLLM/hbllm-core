"""Persistent event & span store resolution helpers for `hbllm.runtime.bootstrap`."""

from __future__ import annotations

import json
import os
import shutil
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import closing
from pathlib import Path
from typing import Any

from hbllm.hcir.kernel.tenant_paths import (
    assert_no_unmigrated_legacy_learning_dir,
    legacy_sanitized_tenant_name,
    tenant_learning_scope_dir,
)

__all__ = [
    "assert_no_unmigrated_legacy_learning_dir",
    "close_runtime_stores",
    "count_consolidated_skills",
    "flush_persistent_stores",
    "hydrate_and_recover_runtime",
    "learning_storage_kwargs",
    "legacy_sanitized_tenant_name",
    "migrate_legacy_tenant_learning_ledgers",
    "open_runtime_stores",
    "resolve_learning_storage",
    "summarize_skill_inventory",
    "tenant_learning_scope_dir",
]


def _inspect_learning_db_details(
    db_path: Path, tables: tuple[str, ...]
) -> tuple[dict[str, int], set[str], int, dict[str, list[tuple[str, ...]]], set[str]]:
    """Inspect SQLite integrity, row counts, tenant columns, blank rows, and sorted key identities."""
    from hbllm.persistence.sqlite_profiles import open_connection

    counts: dict[str, int] = {}
    tenants_found: set[str] = set()
    blank_attributed_rows = 0
    identities: dict[str, list[tuple[str, ...]]] = {}
    receipt_keys_seen: set[str] = set()

    id_cols_by_table: dict[str, tuple[str, ...]] = {
        "option_receipt_dedup": ("receipt_key", "status", "fence_token"),
        "option_learning_outbox": (
            "receipt_key",
            "tenant_id",
            "option_id",
            "trial_id",
            "fence_token",
            "status",
            "disposition",
        ),
        "learner_wake_inbox": (
            "tenant_scope",
            "receipt_key",
            "trace_id",
            "trial_id",
            "fence_token",
            "stream_digest",
        ),
        "learner_consolidated_traces": ("skill_id", "trace_id"),
    }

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
            for tenant_col in ("tenant_id", "tenant_scope"):
                if tenant_col in cols:
                    blank_attributed_rows += int(
                        conn.execute(
                            f'SELECT COUNT(*) FROM "{tbl}" WHERE "{tenant_col}" IS NULL OR TRIM("{tenant_col}") = ""'
                        ).fetchone()[0]
                    )
                    for row in conn.execute(
                        f'SELECT DISTINCT "{tenant_col}" FROM "{tbl}" WHERE TRIM("{tenant_col}") != ""'
                    ).fetchall():
                        if row[0]:
                            tenants_found.add(str(row[0]))
            if "receipt_key" in cols:
                for row in conn.execute(
                    f'SELECT receipt_key FROM "{tbl}" WHERE TRIM(receipt_key) != ""'
                ).fetchall():
                    if row[0]:
                        receipt_keys_seen.add(str(row[0]))
            proj = [c for c in id_cols_by_table.get(tbl, ()) if c in cols]
            if proj:
                col_expr = ", ".join(f'"{c}"' for c in proj)
                rows = conn.execute(f'SELECT {col_expr} FROM "{tbl}"').fetchall()
                identities[tbl] = sorted(
                    tuple("" if v is None else str(v) for v in r) for r in rows
                )
    return counts, tenants_found, blank_attributed_rows, identities, receipt_keys_seen


def _backup_sqlite_file(src: Path, dst: Path) -> None:
    """Copy a SQLite DB cleanly via sqlite3 online backup API without losing WAL transactions."""
    from hbllm.persistence.sqlite_profiles import open_connection

    dst.parent.mkdir(parents=True, exist_ok=True)
    with (
        closing(open_connection(str(src), profile="default")) as src_conn,
        closing(open_connection(str(dst), profile="default")) as dst_conn,
    ):
        src_conn.backup(dst_conn)


def _quarantine_legacy_dir(
    entry: Path,
    tenants_root: Path,
    *,
    candidates: list[str],
    db_tenants_observed: set[str],
    blank_rows: int,
    reason: str,
) -> None:
    """Move an unattributable/conflicting legacy directory into _quarantine cleanly."""
    q_dir = tenants_root / "_quarantine" / entry.name
    if q_dir.exists():
        q_dir = tenants_root / "_quarantine" / f"{entry.name}__{time.time_ns()}"
    q_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(entry), str(q_dir))
    (q_dir / ".quarantine_reason.txt").write_text(
        json.dumps(
            {
                "legacy_dir": entry.name,
                "reason": reason,
                "candidates": candidates,
                "db_tenants_observed": sorted(db_tenants_observed),
                "blank_attributed_rows": blank_rows,
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )


def migrate_legacy_tenant_learning_ledgers(
    base_learning_dir: Path | str,
    *,
    authorized_tenants: Sequence[str],
    tenant_mapping: Mapping[str, str] | None = None,
    phase_hook: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Offline, idempotent, fail-closed migration from legacy sanitized tenant ledger directories.

    Proves single-tenant ownership from actual DB columns (`tenant_scope` in inbox and
    `tenant_id` in outbox), rejects unauthorized explicit mappings, quarantines blank/mixed/
    colliding ambiguity, avoids suffix-only skipping of legacy dirs like ``foo__1234abcd``,
    verifies sorted row identities & receipt linkage, preserves prior backups, and cleans staging on failure.
    """
    base_dir = Path(base_learning_dir)
    tenants_root = base_dir / "tenants"
    result: dict[str, Any] = {"migrated": [], "skipped": [], "quarantined": []}
    if not tenants_root.is_dir():
        return result

    authorized_set = {str(t) for t in authorized_tenants if str(t).strip()}
    explicit_map = {str(k): str(v) for k, v in (tenant_mapping or {}).items()}
    unauthorized_targets = sorted({v for v in explicit_map.values() if v not in authorized_set})
    if unauthorized_targets:
        raise ValueError(
            f"Explicit tenant_mapping references unauthorized tenant(s): {unauthorized_targets}"
        )

    db_specs: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("option_dedup.db", ("option_receipt_dedup", "option_learning_outbox")),
        (
            "library_learner_inbox.db",
            ("learner_wake_inbox", "learner_consolidated_traces"),
        ),
    )

    by_legacy: dict[str, list[str]] = {}
    authorized_scope_names: dict[str, str] = {}
    for t_str in sorted(authorized_set):
        by_legacy.setdefault(legacy_sanitized_tenant_name(t_str), []).append(t_str)
        authorized_scope_names[tenant_learning_scope_dir(base_dir, t_str).name] = t_str

    for entry in sorted(tenants_root.iterdir(), key=lambda p: p.name):
        if not entry.is_dir() or entry.name.startswith(".") or entry.name == "_quarantine":
            continue

        # Only treat `entry` as a verified destination directory if its name matches an
        # authorized tenant's canonical `<percent_encoded>__<sha256[:8]>` directory AND
        # its manifest/DB content positively confirms that exact tenant!
        if entry.name in authorized_scope_names:
            expected_t = authorized_scope_names[entry.name]
            mf_path = entry / ".migration_manifest.json"
            if mf_path.is_file():
                mf = json.loads(mf_path.read_text(encoding="utf-8"))
                if mf.get("tenant_id") != expected_t or mf.get("status") != "active":
                    raise RuntimeError(
                        f"Manifest in canonical dir '{entry}' mismatches expected tenant '{expected_t}'"
                    )
                result["skipped"].append(expected_t)
                continue
            # Active unmigrated/newly-created canonical dir: still verify no foreign DB tenants
            dest_tenants: set[str] = set()
            for fname, tbls in db_specs:
                p = entry / fname
                if p.is_file():
                    _, dt, _, _, _ = _inspect_learning_db_details(p, tbls)
                    dest_tenants.update(dt)
            if dest_tenants and dest_tenants != {expected_t}:
                raise RuntimeError(
                    f"Canonical tenant dir '{entry}' contains conflicting rows for {sorted(dest_tenants)}"
                )
            continue

        present_dbs = [fname for fname, _ in db_specs if (entry / fname).is_file()]
        if not present_dbs:
            continue

        cands = list(dict.fromkeys(by_legacy.get(entry.name, ())))
        db_tenants_all: set[str] = set()
        total_blank_rows = 0
        src_counts: dict[str, dict[str, int]] = {}
        src_identities: dict[str, dict[str, list[tuple[str, ...]]]] = {}
        src_receipts_by_db: dict[str, set[str]] = {}
        for fname, tbls in db_specs:
            p = entry / fname
            if p.is_file():
                cnt, found, blanks, ids, rkeys = _inspect_learning_db_details(p, tbls)
                src_counts[fname] = cnt
                db_tenants_all.update(found)
                total_blank_rows += blanks
                src_identities[fname] = ids
                src_receipts_by_db[fname] = rkeys

        mapped_target = explicit_map.get(entry.name)

        # Reject/quarantine mixed-tenant or blank-attributed DB rows unconditionally
        if total_blank_rows > 0 or len(db_tenants_all) > 1:
            _quarantine_legacy_dir(
                entry,
                tenants_root,
                candidates=cands,
                db_tenants_observed=db_tenants_all,
                blank_rows=total_blank_rows,
                reason="mixed_or_unattributed_tenant_rows",
            )
            result["quarantined"].append(entry.name)
            continue

        # Must resolve unambiguously to a single authorized tenant
        target_tenant: str | None = None
        if mapped_target is not None:
            if mapped_target not in authorized_set:
                raise ValueError(f"Unauthorized explicit tenant_mapping target '{mapped_target}'")
            if len(cands) > 1 and mapped_target not in db_tenants_all:
                _quarantine_legacy_dir(
                    entry,
                    tenants_root,
                    candidates=cands,
                    db_tenants_observed=db_tenants_all,
                    blank_rows=total_blank_rows,
                    reason="ambiguous_colliding_candidates_without_db_proof",
                )
                result["quarantined"].append(entry.name)
                continue
            target_tenant = mapped_target
        elif len(cands) == 1:
            if db_tenants_all == {cands[0]}:
                target_tenant = cands[0]
            else:
                # Either DB attributed another tenant OR had zero tenant attribution (empty evidence)
                _quarantine_legacy_dir(
                    entry,
                    tenants_root,
                    candidates=cands,
                    db_tenants_observed=db_tenants_all,
                    blank_rows=total_blank_rows,
                    reason=(
                        "wrong_tenant_db_attribution"
                        if db_tenants_all
                        else "empty_tenant_attribution_evidence"
                    ),
                )
                result["quarantined"].append(entry.name)
                continue
        else:
            _quarantine_legacy_dir(
                entry,
                tenants_root,
                candidates=cands,
                db_tenants_observed=db_tenants_all,
                blank_rows=total_blank_rows,
                reason="no_unique_authorized_tenant_candidate",
            )
            result["quarantined"].append(entry.name)
            continue

        if db_tenants_all and db_tenants_all != {target_tenant}:
            _quarantine_legacy_dir(
                entry,
                tenants_root,
                candidates=cands,
                db_tenants_observed=db_tenants_all,
                blank_rows=total_blank_rows,
                reason="explicit_mapping_contradicts_db_attribution",
            )
            result["quarantined"].append(entry.name)
            continue

        scope_dir = tenant_learning_scope_dir(base_dir, target_tenant)
        if scope_dir.exists() and any((scope_dir / f).exists() for f, _ in db_specs):
            raise RuntimeError(
                f"Refusing migration for '{target_tenant}': conflicting active destination '{scope_dir}' already exists"
            )

        staging_dir = tenants_root / f".staging_{scope_dir.name}"
        if staging_dir.exists():
            raise RuntimeError(
                f"Existing incomplete staging dir '{staging_dir}' requires offline cleanup/recovery before retry"
            )
        staging_dir.mkdir(parents=True, exist_ok=False)
        try:
            for fname, _ in db_specs:
                src_db = entry / fname
                if src_db.is_file():
                    _backup_sqlite_file(src_db, staging_dir / fname)

            if phase_hook is not None:
                phase_hook("after_copy")

            dst_receipts_by_db: dict[str, set[str]] = {}
            for fname, tbls in db_specs:
                dst_db = staging_dir / fname
                if not dst_db.is_file():
                    continue
                cnt_dst, tenants_dst, blanks_dst, ids_dst, rkeys_dst = _inspect_learning_db_details(
                    dst_db, tbls
                )
                dst_receipts_by_db[fname] = rkeys_dst
                if cnt_dst != src_counts.get(fname, {}):
                    raise RuntimeError(
                        f"Verification count mismatch for {fname}: {cnt_dst} != {src_counts.get(fname)}"
                    )
                if ids_dst != src_identities.get(fname, {}):
                    raise RuntimeError(f"Verification row-identity mismatch for {fname}")
                if blanks_dst != 0 or (tenants_dst and tenants_dst != {target_tenant}):
                    raise RuntimeError(
                        f"Verification tenant ownership mismatch for {fname}: {tenants_dst}"
                    )

            # Verify cross-DB accepted receipt linkage when both DBs exist
            if (
                "option_dedup.db" in dst_receipts_by_db
                and "library_learner_inbox.db" in dst_receipts_by_db
            ):
                from hbllm.persistence.sqlite_profiles import open_connection

                with closing(open_connection(str(staging_dir / "option_dedup.db"))) as od_conn:
                    outbox_acc = {
                        str(r[0])
                        for r in od_conn.execute(
                            "SELECT receipt_key FROM option_learning_outbox "
                            "WHERE disposition IN ('accepted', 'already_accepted') AND TRIM(receipt_key) != ''"
                        ).fetchall()
                    }
                inbox_keys = {
                    row[1]
                    for row in src_identities.get("library_learner_inbox.db", {}).get(
                        "learner_wake_inbox", []
                    )
                    if len(row) > 1
                }
                missing_linked = sorted(outbox_acc - inbox_keys)
                if missing_linked:
                    raise RuntimeError(
                        f"Cross-DB receipt linkage check failed: missing inbox keys {missing_linked}"
                    )

            (staging_dir / ".migration_manifest.json").write_text(
                json.dumps(
                    {
                        "tenant_id": target_tenant,
                        "legacy_dir": entry.name,
                        "counts": src_counts,
                        "status": "active",
                    },
                    sort_keys=True,
                ),
                encoding="utf-8",
            )
            if phase_hook is not None:
                phase_hook("after_verify")

            # Preserve any existing backup by using a unique timestamped directory name
            backup_dir = (
                tenants_root
                / ".backup_legacy"
                / f"{entry.name}__{scope_dir.name}__{time.time_ns()}"
            )
            backup_dir.parent.mkdir(parents=True, exist_ok=True)
            os.replace(str(entry), str(backup_dir))
            try:
                if scope_dir.exists():
                    scope_dir.rmdir()
                os.replace(str(staging_dir), str(scope_dir))
            except Exception:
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
