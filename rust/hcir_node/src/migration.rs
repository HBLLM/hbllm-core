//! M5/R4 isolated data conversion & migration engine (`G09`, Section 9 runbook).
//!
//! Implements:
//! 1. Inventory of source records & digest.
//! 2. Isolated read-only backup copy before touching target.
//! 3. `LegacyAliasMap` ID remapping + collision quarantine.
//! 4. Derived count/digest verification.
//! 5. Idempotent double-replay (zero extra writes on second pass).
//! 6. Reversible rollback preserving original source untouched.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use hbllm_hcir_kernel::{LegacyAliasMap, Partition, SymbolId};
use serde::{Deserialize, Serialize};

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
}
