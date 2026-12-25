//! M5/R4 isolated data conversion & migration engine (`G09`, Section 9 runbook).
//!
//! Implements:
//! 1. Inventory of source records & digest.
//! 2. Isolated read-only backup copy before touching target.
//! 3. `LegacyAliasMap` ID remapping + collision quarantine.
//! 4. Derived count/digest verification.
//! 5. Idempotent double-replay (zero extra writes on second pass).
//! 6. Reversible rollback preserving original source untouched.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::Path;

use hbllm_hcir_cognition::hbllm_hcir_graph::FastNode;
use hbllm_hcir_kernel::{LegacyAliasMap, Partition, SymbolId, WorkspaceRuntime};
use serde::{Deserialize, Serialize};

use crate::large_io::AtomicDocumentStore;
use crate::sqlite_reader::SqliteReader;
use crate::state_persist::WORKSPACE_STATE_EXT_KEY;

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct LegacySourceRecord {
    pub legacy_id: String,
    pub tenant_id: String,
    pub workspace_id: String,
    pub kind: String,
    pub payload: String,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct MigratedRecord {
    pub opaque_id: String,
    pub legacy_id: String,
    pub kind: String,
    pub payload: String,
    pub digest: String,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct MigrationTargetState {
    pub watermark: u64,
    pub records: BTreeMap<String, MigratedRecord>,
    pub quarantined: Vec<String>,
    pub alias_entries: Vec<(String, String)>,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct MigrationReport {
    pub source_count: usize,
    pub migrated_count: usize,
    pub quarantined_count: usize,
    pub writes_performed: usize,
    pub target_digest: String,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct SqliteTableInventory {
    pub table: String,
    pub row_count: usize,
    pub columns: Vec<String>,
    pub disposition: Option<SqlTableDisposition>,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct SqliteMigrationReport {
    pub page_size: usize,
    pub committed_wal_frames: usize,
    pub ignored_uncommitted_wal_frames: usize,
    pub table_inventory: Vec<SqliteTableInventory>,
    pub unknown_tables: Vec<String>,
    pub skipped_retired_or_test_tables: Vec<String>,
    pub migration: MigrationReport,
}

#[derive(Default)]
pub struct DataMigrationEngine;

impl DataMigrationEngine {
    pub fn new() -> Self {
        Self
    }

    /// Create an isolated backup copy of `src_path` at `backup_path` (source untouched).
    pub fn backup_file(&self, src_path: &Path, backup_path: &Path) -> Result<String, String> {
        let bytes = fs::read(src_path).map_err(|e| e.to_string())?;
        if let Some(parent) = backup_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
        }
        fs::write(backup_path, &bytes).map_err(|e| e.to_string())?;
        Ok(blake3::hash(&bytes).to_hex().to_string())
    }

    /// Restore `backup_path` to `dst_path`, verifying digest matches if provided.
    pub fn restore_file(
        &self,
        backup_path: &Path,
        dst_path: &Path,
        expected_digest: Option<&str>,
    ) -> Result<String, String> {
        let bytes = fs::read(backup_path).map_err(|e| e.to_string())?;
        let digest = blake3::hash(&bytes).to_hex().to_string();
        if let Some(exp) = expected_digest {
            if digest != exp {
                return Err(format!("backup digest mismatch: {digest} != {exp}"));
            }
        }
        if let Some(parent) = dst_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
        }
        fs::write(dst_path, &bytes).map_err(|e| e.to_string())?;
        Ok(digest)
    }

    /// Migrate legacy records into `target` idempotently using `LegacyAliasMap`.
    /// Running a second time with the same records yields `writes_performed == 0`.
    pub fn run_isolated_migration(
        &self,
        sources: &[LegacySourceRecord],
        aliases: &mut LegacyAliasMap,
        target: &mut MigrationTargetState,
        watermark: u64,
    ) -> MigrationReport {
        let mut writes = 0usize;

        for rec in sources {
            let hash = blake3::hash(
                format!("{}|{}|{}", rec.tenant_id, rec.workspace_id, rec.legacy_id).as_bytes(),
            );
            let mut id_bytes = [0u8; 16];
            id_bytes.copy_from_slice(&hash.as_bytes()[..16]);
            let sym_id = SymbolId(id_bytes);
            let opaque_id = format!("sym:{}", &hash.to_hex()[..16]);
            let digest = blake3::hash(format!("{}|{}", rec.kind, rec.payload).as_bytes())
                .to_hex()
                .to_string();

            if let Some(existing) = target.records.get(&opaque_id) {
                if existing.digest == digest {
                    continue; // idempotent replay: zero writes!
                }
                if !target.quarantined.contains(&rec.legacy_id) {
                    target.quarantined.push(rec.legacy_id.clone());
                }
                continue;
            }

            let Ok(partition) = Partition::from_legacy_delimited(&format!(
                "{}::{}::migrator",
                rec.tenant_id, rec.workspace_id
            )) else {
                if !target.quarantined.contains(&rec.legacy_id) {
                    target.quarantined.push(rec.legacy_id.clone());
                }
                continue;
            };
            if aliases
                .register_alias(partition, &rec.legacy_id, sym_id)
                .is_err()
            {
                if !target.quarantined.contains(&rec.legacy_id) {
                    target.quarantined.push(rec.legacy_id.clone());
                }
                continue;
            }

            target.records.insert(
                opaque_id.clone(),
                MigratedRecord {
                    opaque_id: opaque_id.clone(),
                    legacy_id: rec.legacy_id.clone(),
                    kind: rec.kind.clone(),
                    payload: rec.payload.clone(),
                    digest,
                },
            );
            target
                .alias_entries
                .push((rec.legacy_id.clone(), opaque_id));
            writes += 1;
        }

        if watermark > target.watermark {
            target.watermark = watermark;
        }
        let target_bytes = serde_json::to_vec(&target.records).unwrap_or_default();
        MigrationReport {
            source_count: sources.len(),
            migrated_count: target.records.len(),
            quarantined_count: target.quarantined.len(),
            writes_performed: writes,
            target_digest: blake3::hash(&target_bytes).to_hex().to_string(),
        }
    }

    /// Inspect a legacy SQLite format-3 database (including committed-only `-wal` frames)
    /// and classify every user table against [`classify_sql_table`] (`G09`).
    pub fn inspect_sqlite(&self, db_path: &Path) -> Result<Vec<SqliteTableInventory>, String> {
        let reader = SqliteReader::open(db_path)?;
        let snap = reader.read_all_tables()?;
        Ok(snap
            .tables
            .into_iter()
            .map(|t| SqliteTableInventory {
                disposition: classify_sql_table(&t.name),
                table: t.name,
                row_count: t.rows.len(),
                columns: t.columns,
            })
            .collect())
    }

    /// Read a legacy SQLite format-3 database (+ committed-only `-wal` frames) purely in Rust
    /// and migrate active records idempotently through [`Self::run_isolated_migration`].
    ///
    /// - Preserves explicit `tenant_id` / `workspace_id` columns whenever present, otherwise uses
    ///   the caller's explicit fallback scope (never guesses across mixed tenants).
    /// - Classifies every table via [`classify_sql_table`]; retired/test-fixture tables are skipped
    ///   explicitly and unknown tables are reported in `unknown_tables` without silent import.
    /// - Running twice yields `migration.writes_performed == 0` with identical `target_digest`.
    pub fn migrate_sqlite(
        &self,
        db_path: &Path,
        default_tenant_id: &str,
        default_workspace_id: &str,
        aliases: &mut LegacyAliasMap,
        target: &mut MigrationTargetState,
        watermark: u64,
    ) -> Result<SqliteMigrationReport, String> {
        if default_tenant_id.trim().is_empty() || default_workspace_id.trim().is_empty() {
            return Err("default_tenant_id and default_workspace_id must be non-empty".to_string());
        }
        let reader = SqliteReader::open(db_path)?;
        let snap = reader.read_all_tables()?;
        let mut table_inventory = Vec::with_capacity(snap.tables.len());
        let mut unknown_tables = Vec::new();
        let mut skipped_retired_or_test_tables = Vec::new();
        let mut records = Vec::new();

        for table in snap.tables {
            let disp = classify_sql_table(&table.name);
            table_inventory.push(SqliteTableInventory {
                table: table.name.clone(),
                row_count: table.rows.len(),
                columns: table.columns.clone(),
                disposition: disp,
            });
            match disp {
                None => {
                    unknown_tables.push(table.name);
                    continue;
                }
                Some(SqlTableDisposition::RetiredNoFallback)
                | Some(SqlTableDisposition::TestFixtureOnly) => {
                    skipped_retired_or_test_tables.push(table.name);
                    continue;
                }
                Some(_) => {}
            }
            for row in table.rows {
                let tenant_id = row
                    .values
                    .get("tenant_id")
                    .and_then(|v| v.as_text())
                    .filter(|s| !s.is_empty())
                    .unwrap_or(default_tenant_id)
                    .to_string();
                let workspace_id = row
                    .values
                    .get("workspace_id")
                    .and_then(|v| v.as_text())
                    .filter(|s| !s.is_empty())
                    .unwrap_or(default_workspace_id)
                    .to_string();
                let row_key = row
                    .values
                    .get("id")
                    .or_else(|| row.values.get("doc_id"))
                    .or_else(|| row.values.get("concept_id"))
                    .or_else(|| row.values.get("key"))
                    .or_else(|| row.values.get("node_id"))
                    .map(|v| v.to_lossless_string())
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| format!("rowid:{}", row.rowid));
                let legacy_id = format!("{}:{}", table.name, row_key);
                let payload = serde_json::to_string(&row.values)
                    .map_err(|e| format!("serialize sqlite row {legacy_id}: {e}"))?;
                records.push(LegacySourceRecord {
                    legacy_id,
                    tenant_id,
                    workspace_id,
                    kind: table.name.clone(),
                    payload,
                });
            }
        }

        let migration = self.run_isolated_migration(&records, aliases, target, watermark);
        Ok(SqliteMigrationReport {
            page_size: snap.page_size,
            committed_wal_frames: snap.committed_wal_frames,
            ignored_uncommitted_wal_frames: snap.ignored_uncommitted_wal_frames,
            table_inventory,
            unknown_tables,
            skipped_retired_or_test_tables,
            migration,
        })
    }

    /// Directly import a legacy SQLite format-3 database (+ committed-only `-wal` frames)
    /// into a live caller-scoped [`WorkspaceRuntime`] and [`AtomicDocumentStore`] (`G09`, `G14`).
    ///
    /// - **Zero `tenant_id` / `workspace_id` parameters**: scope is derived solely from
    ///   `runtime.partition()`.
    /// - Rows explicitly tagged for another tenant or workspace are **quarantined** (never leaked).
    /// - `large_io_doc_tombstones` are applied via `docs.scoped(...).forget(...)`.
    /// - `hcir_documents`, `hcir_spans`, and `hybrid_spans` are published via
    ///   `docs.scoped(...).publish(...)` and never resurrect tombstoned documents.
    /// - All other active rows are committed atomically as homoiconic `FastNode`s in ONE
    ///   `runtime.transact_graph_and_extension(...)` transaction.
    /// - Running a second time is strictly idempotent (`migration.writes_performed == 0`).
    pub fn migrate_sqlite_into_workspace(
        &self,
        db_path: &Path,
        runtime: &mut WorkspaceRuntime,
        docs: &mut AtomicDocumentStore,
        aliases: &mut LegacyAliasMap,
        watermark: u64,
    ) -> Result<SqliteMigrationReport, String> {
        let partition = runtime.partition().clone();
        let target_tenant = partition.tenant_id();
        let target_ws = partition.workspace_id();

        let reader = SqliteReader::open(db_path)?;
        let snap = reader.read_all_tables()?;
        let mut table_inventory = Vec::with_capacity(snap.tables.len());
        let mut unknown_tables = Vec::new();
        let mut skipped_retired_or_test_tables = Vec::new();
        let mut source_count = 0usize;
        let mut migrated_count = 0usize;
        let mut quarantined_count = 0usize;
        let mut writes = 0usize;
        let mut digest_entries: BTreeMap<String, String> = BTreeMap::new();
        let mut staged_nodes: Vec<FastNode> = Vec::new();

        for table in snap.tables {
            let disp = classify_sql_table(&table.name);
            table_inventory.push(SqliteTableInventory {
                table: table.name.clone(),
                row_count: table.rows.len(),
                columns: table.columns.clone(),
                disposition: disp,
            });
            match disp {
                None => {
                    unknown_tables.push(table.name);
                    continue;
                }
                Some(SqlTableDisposition::RetiredNoFallback)
                | Some(SqlTableDisposition::TestFixtureOnly) => {
                    skipped_retired_or_test_tables.push(table.name);
                    continue;
                }
                Some(_) => {}
            }

            for row in table.rows {
                source_count += 1;
                let row_tenant = row
                    .values
                    .get("tenant_id")
                    .and_then(|v| v.as_text())
                    .filter(|s| !s.is_empty());
                let row_ws = row
                    .values
                    .get("workspace_id")
                    .and_then(|v| v.as_text())
                    .filter(|s| !s.is_empty());
                if row_tenant.is_some_and(|t| t != target_tenant)
                    || row_ws.is_some_and(|w| w != target_ws)
                {
                    quarantined_count += 1;
                    continue;
                }

                let row_key = row
                    .values
                    .get("id")
                    .or_else(|| row.values.get("doc_id"))
                    .or_else(|| row.values.get("concept_id"))
                    .or_else(|| row.values.get("key"))
                    .or_else(|| row.values.get("node_id"))
                    .map(|v| v.to_lossless_string())
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| format!("rowid:{}", row.rowid));
                let legacy_id = format!("{}:{}", table.name, row_key);
                let payload = serde_json::to_string(&row.values)
                    .map_err(|e| format!("serialize sqlite row {legacy_id}: {e}"))?;
                let digest = blake3::hash(format!("{}|{}", table.name, payload).as_bytes())
                    .to_hex()
                    .to_string();

                if table.name == "large_io_doc_tombstones" {
                    let doc_id = row
                        .values
                        .get("doc_id")
                        .or_else(|| row.values.get("id"))
                        .or_else(|| row.values.get("key"))
                        .map(|v| v.to_lossless_string())
                        .unwrap_or_else(|| row_key.clone());
                    let already_forgotten = docs
                        .read_scoped(&runtime.workspace().read_view())
                        .is_forgotten(&doc_id);
                    if !already_forgotten {
                        docs.scoped(runtime.workspace()).forget(&doc_id)?;
                        writes += 1;
                    }
                    migrated_count += 1;
                    digest_entries.insert(format!("tombstone:{doc_id}"), digest);
                    continue;
                }

                if matches!(
                    table.name.as_str(),
                    "hcir_documents" | "hcir_spans" | "hybrid_spans"
                ) {
                    let doc_id = row
                        .values
                        .get("doc_id")
                        .or_else(|| row.values.get("id"))
                        .map(|v| v.to_lossless_string())
                        .unwrap_or_else(|| row_key.clone());
                    let doc_key = if table.name == "hcir_documents" {
                        doc_id
                    } else {
                        format!("{}:{row_key}", table.name)
                    };
                    let span_text = row
                        .values
                        .get("content")
                        .or_else(|| row.values.get("text"))
                        .or_else(|| row.values.get("span_text"))
                        .or_else(|| row.values.get("body"))
                        .or_else(|| row.values.get("payload"))
                        .and_then(|v| v.as_text())
                        .map(str::to_string)
                        .unwrap_or_else(|| payload.clone());
                    let spans = vec![span_text];
                    let view = runtime.workspace().read_view();
                    let reader_sc = docs.read_scoped(&view);
                    if reader_sc.is_forgotten(&doc_key) {
                        migrated_count += 1;
                        digest_entries.insert(format!("doc_forgotten:{doc_key}"), digest);
                        continue;
                    }
                    if let Some(pinned) = reader_sc.pin_active(&doc_key) {
                        if pinned.spans == spans {
                            migrated_count += 1;
                            digest_entries.insert(format!("doc:{doc_key}"), digest);
                        } else {
                            quarantined_count += 1;
                        }
                        continue;
                    }
                    drop(view);
                    docs.scoped(runtime.workspace()).publish(
                        &doc_key,
                        None,
                        spans,
                        vec![],
                        None,
                    )?;
                    writes += 1;
                    migrated_count += 1;
                    digest_entries.insert(format!("doc:{doc_key}"), digest);
                    continue;
                }

                let hash = blake3::hash(
                    format!("{}|{}|{}", target_tenant, target_ws, legacy_id).as_bytes(),
                );
                let mut id_bytes = [0u8; 16];
                id_bytes.copy_from_slice(&hash.as_bytes()[..16]);
                let sym_id = SymbolId(id_bytes);
                let opaque_id = format!("sym:{}", &hash.to_hex()[..16]);

                let existing = runtime
                    .workspace()
                    .read_view()
                    .get_node(&opaque_id)
                    .map_err(|e| format!("{e:?}"))?;
                if let Some(node) = existing {
                    if node.properties.get("digest").map(String::as_str) == Some(digest.as_str()) {
                        migrated_count += 1;
                        digest_entries.insert(opaque_id, digest);
                    } else {
                        quarantined_count += 1;
                    }
                    continue;
                }

                if aliases
                    .register_alias(partition.clone(), &legacy_id, sym_id)
                    .is_err()
                {
                    quarantined_count += 1;
                    continue;
                }

                let mut props = HashMap::new();
                props.insert("legacy_id".to_string(), legacy_id);
                props.insert("kind".to_string(), table.name.clone());
                props.insert("payload".to_string(), payload);
                props.insert("digest".to_string(), digest.clone());
                props.insert("source_table".to_string(), table.name.clone());
                props.insert("watermark".to_string(), watermark.to_string());
                staged_nodes.push(FastNode {
                    id: opaque_id.clone(),
                    node_type: format!("migrated:{}", table.name),
                    lifecycle: "ACTIVE".to_string(),
                    properties: props,
                    created_at: watermark as f64,
                });
                digest_entries.insert(opaque_id, digest);
                migrated_count += 1;
                writes += 1;
            }
        }

        if !staged_nodes.is_empty() {
            runtime
                .transact_graph_and_extension(WORKSPACE_STATE_EXT_KEY, |graph, _prev_ext| {
                    for node in staged_nodes {
                        *graph = graph.with_node_added(node);
                    }
                    Ok((None, ()))
                })
                .map_err(|e| format!("{e:?}"))?;
        }

        let target_bytes = serde_json::to_vec(&digest_entries).unwrap_or_default();
        Ok(SqliteMigrationReport {
            page_size: snap.page_size,
            committed_wal_frames: snap.committed_wal_frames,
            ignored_uncommitted_wal_frames: snap.ignored_uncommitted_wal_frames,
            table_inventory,
            unknown_tables,
            skipped_retired_or_test_tables,
            migration: MigrationReport {
                source_count,
                migrated_count,
                quarantined_count,
                writes_performed: writes,
                target_digest: blake3::hash(&target_bytes).to_hex().to_string(),
            },
        })
    }
}

/// Authoritative native disposition for every legacy SQLite/SQL table listed in
/// `reports/migration-progress/sql-candidates.tsv` (63 unique tables, 85 references).
/// Zero silent SQLite runtime fallback: every table maps explicitly to a pure-Rust store
/// or is explicitly quarantined/retired.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SqlTableDisposition {
    /// Mapped to `hbllm_hcir_kernel` snapshot/journal/meta/index stores.
    KernelStore,
    /// Mapped to `hbllm_semantic_search` / `AtomicDocumentStore` span & tombstone stores.
    SpanIndex,
    /// Mapped to `hbllm_hcir_kernel::NativeOntologyStore` & evidence/claim stores.
    OntologyStore,
    /// Mapped to `hbllm_hcir_codec::LexicalIndex` & transliteration stores.
    LexiconStore,
    /// Mapped to `hbllm_node::AuthService` / `PermissionEngine` RBAC stores.
    AuthStore,
    /// Mapped to `hbllm_hcir_vm::EffectOperationLedger` / `DeviceDispatchOwner`.
    EffectLedger,
    /// Mapped to `hbllm_node::FederationNode` replay ledger.
    FederationLedger,
    /// Mapped to `hbllm_hcir_cognition::learning` inbox/outbox/promotion stores.
    LearningStore,
    /// Mapped to `hbllm_node::server` scoped preferences/voices/workspaces.
    ScopedPreferenceStore,
    /// Legacy KV / quarantine archive converted offline via `DataMigrationEngine`.
    KvArchiveMigrateOnly,
    /// Retired legacy table with zero runtime SQLite fallback.
    RetiredNoFallback,
    /// Test-only SQL fixture table (not part of production runtime).
    TestFixtureOnly,
}

/// Classify a legacy SQL table name from `sql-candidates.tsv` into its authoritative
/// pure-Rust disposition. Returns `None` for unrecognized tables (fail-closed).
pub fn classify_sql_table(table: &str) -> Option<SqlTableDisposition> {
    use SqlTableDisposition::*;
    match table {
        // Kernel snapshot, journal, index & schema metadata
        "active_workspaces" | "audit_trail" | "hcir_edges_index" | "hcir_events" | "hcir_meta"
        | "hcir_nodes_index" | "hcir_snapshots" | "idx_meta" | "schema_migrations"
        | "workspaces" => Some(KernelStore),

        // Large-I/O span index, documents, postings & tombstones
        "hcir_documents"
        | "hcir_spans"
        | "hybrid_postings"
        | "hybrid_spans"
        | "hybrid_symbol_postings"
        | "large_io_doc_owners"
        | "large_io_doc_tombstones" => Some(SpanIndex),

        // Ontology, claims, evidence, concepts & semantic relations
        "concept_alignments"
        | "hcir_claim_doc_state"
        | "hcir_claims"
        | "hcir_evidence_collections"
        | "hcir_evidence_conflicts"
        | "hcir_evidence_executions"
        | "hypernym_edges"
        | "ontology_meta"
        | "ontology_source_support"
        | "semantic_relations" => Some(OntologyStore),

        // Multilingual lexicon, dictionary & transliteration tables
        "dictionary" | "lexical_entries" | "lexical_senses" | "surface_forms"
        | "transliterations" => Some(LexiconStore),

        // Auth, RBAC, tenancy & owner-rule governance
        "owner_rules" | "permission_audit" | "permission_grants" | "permission_meta"
        | "role_assignments" | "tenant_parents" | "tenants" => Some(AuthStore),

        // Effect execution, tool usage & task ownership ledgers
        "effect_operations"
        | "task_conversation_owners"
        | "task_proposal_runs"
        | "tool_logs"
        | "tool_sequences"
        | "tool_usage" => Some(EffectLedger),

        // Federation replay ledger
        "federation_replay_ledger" => Some(FederationLedger),

        // Wake-sleep learning, receipts, option outbox & perception events
        "learner_consolidated_traces"
        | "learner_publication_intents"
        | "learner_revoked_receipts"
        | "learner_wake_inbox"
        | "option_learning_outbox"
        | "option_receipt_dedup"
        | "perception_events" => Some(LearningStore),

        // Scoped voice preferences/profiles
        "voice_preferences" | "voice_profiles" => Some(ScopedPreferenceStore),

        // Legacy KV tables migrated offline through DataMigrationEngine
        "kv_store" | "kv_store_quarantine" | "kv_store_v2" => Some(KvArchiveMigrateOnly),

        // Retired legacy tables (no SQLite fallback)
        "checkpoints" | "log" | "messages" | "seen_hashes" => Some(RetiredNoFallback),

        // Test-only fixture table
        "test" => Some(TestFixtureOnly),

        _ => None,
    }
}

/// Complete sorted inventory of all 63 unique table names classified by [`classify_sql_table`].
pub const ALL_63_SQL_TABLES: [&str; 63] = [
    "active_workspaces",
    "audit_trail",
    "checkpoints",
    "concept_alignments",
    "dictionary",
    "effect_operations",
    "federation_replay_ledger",
    "hcir_claim_doc_state",
    "hcir_claims",
    "hcir_documents",
    "hcir_edges_index",
    "hcir_events",
    "hcir_evidence_collections",
    "hcir_evidence_conflicts",
    "hcir_evidence_executions",
    "hcir_meta",
    "hcir_nodes_index",
    "hcir_snapshots",
    "hcir_spans",
    "hybrid_postings",
    "hybrid_spans",
    "hybrid_symbol_postings",
    "hypernym_edges",
    "idx_meta",
    "kv_store",
    "kv_store_quarantine",
    "kv_store_v2",
    "large_io_doc_owners",
    "large_io_doc_tombstones",
    "learner_consolidated_traces",
    "learner_publication_intents",
    "learner_revoked_receipts",
    "learner_wake_inbox",
    "lexical_entries",
    "lexical_senses",
    "log",
    "messages",
    "ontology_meta",
    "ontology_source_support",
    "option_learning_outbox",
    "option_receipt_dedup",
    "owner_rules",
    "perception_events",
    "permission_audit",
    "permission_grants",
    "permission_meta",
    "role_assignments",
    "schema_migrations",
    "seen_hashes",
    "semantic_relations",
    "surface_forms",
    "task_conversation_owners",
    "task_proposal_runs",
    "tenant_parents",
    "tenants",
    "test",
    "tool_logs",
    "tool_sequences",
    "tool_usage",
    "transliterations",
    "voice_preferences",
    "voice_profiles",
    "workspaces",
];
