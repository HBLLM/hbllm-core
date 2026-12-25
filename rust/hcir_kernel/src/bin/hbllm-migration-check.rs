//! Native pure-Rust `G12` migration ledger validator (`hbllm-migration-check`).
//!
//! Replaces POSIX `sh`/`awk` `migration-check.sh` with a portable, zero-Python,
//! zero-unsafe binary verifying immutable TSV keys, multiplicities, placeholders,
//! proof path hygiene, non-empty non-symlink proof files, and Python retention rules.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use serde::Serialize;

const ALL_TABLES: &[&str] = &[
    "inventory",
    "test-port",
    "entrypoint_matrix",
    "capability_contract_matrix",
    "state_authority_matrix",
    "finding_register",
    "branch_delta",
    "new_tests",
    "architecture",
    "discovery",
    "workspace_ports",
    "v3_delta",
    "v4_delta",
    "acceptance_cases",
];

const PLACEHOLDERS: &[&str] = &[
    "",
    "OPEN",
    "TBD",
    "TODO",
    "NONE",
    "PENDING",
    "UNKNOWN",
    "N/A",
    "-",
    "NULL",
    "UNRESOLVED",
    "SKIP",
];

#[derive(Serialize)]
struct TableReport {
    table: String,
    rows: usize,
    mismatched: usize,
    unresolved: usize,
    ok: bool,
}

#[derive(Serialize)]
struct CheckReport {
    ok: bool,
    tables: Vec<TableReport>,
    missing_proofs: Vec<String>,
}

fn is_invalid_value(s: &str) -> bool {
    if s.len() < 3 {
        return true;
    }
    if s.starts_with(char::is_whitespace) || s.ends_with(char::is_whitespace) {
        return true;
    }
    let upper = s.to_ascii_uppercase();
    PLACEHOLDERS.contains(&upper.as_str())
}

fn is_valid_proof_path(s: &str) -> bool {
    let Some(rest) = s.strip_prefix("proof/") else {
        return false;
    };
    let mut chars = rest.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !(first.is_ascii_alphanumeric() || first == '_' || first == '-') {
        return false;
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-' || c == '.')
}

fn is_valid_migration_state(s: &str) -> bool {
    matches!(s, "PORTED" | "RETAINED" | "RETIRED" | "MERGED")
}

fn is_python_path(s: &str) -> bool {
    s.ends_with(".py") || s.ends_with(".pyi") || s.ends_with(".pyw")
}

fn editable_columns(
    table: &str,
    col_count: usize,
) -> Result<(usize, usize, Option<usize>), String> {
    if table == "inventory" {
        if col_count < 13 {
            return Err(format!("inventory header has only {col_count} columns"));
        }
        Ok((10, 11, Some(12)))
    } else if table.ends_with("_matrix") || table == "finding_register" {
        if col_count < 4 {
            return Err(format!("{table} header has only {col_count} columns"));
        }
        Ok((col_count - 4, col_count - 3, None))
    } else {
        if col_count < 2 {
            return Err(format!("{table} header has only {col_count} columns"));
        }
        Ok((col_count - 2, col_count - 1, None))
    }
}

fn strip_cr(line: &str) -> &str {
    line.strip_suffix('\r').unwrap_or(line)
}

fn row_key(fields: &[&str], a: usize, b: usize, c: Option<usize>) -> String {
    let mut out = String::new();
    for (i, f) in fields.iter().enumerate() {
        if i == a || i == b || c == Some(i) {
            continue;
        }
        out.push('\t');
        out.push_str(f);
    }
    out
}

fn check_table(
    table: &str,
    audit_path: &Path,
    progress_path: &Path,
    proofs_needed: &mut BTreeSet<String>,
) -> Result<TableReport, String> {
    let audit_raw =
        fs::read_to_string(audit_path).map_err(|e| format!("read {audit_path:?}: {e}"))?;
    let prog_raw =
        fs::read_to_string(progress_path).map_err(|e| format!("read {progress_path:?}: {e}"))?;

    let mut audit_lines = audit_raw.lines().map(strip_cr);
    let Some(header) = audit_lines.next() else {
        return Err(format!("empty audit file {audit_path:?}"));
    };
    let header_cols: Vec<&str> = header.split('\t').collect();
    let cols = header_cols.len();
    let (a, b, c) = editable_columns(table, cols)?;

    let mut expected: BTreeMap<String, usize> = BTreeMap::new();
    for line in audit_lines {
        let fields: Vec<&str> = line.split('\t').collect();
        *expected.entry(row_key(&fields, a, b, c)).or_insert(0) += 1;
    }

    let mut mismatched = 0usize;
    let mut unresolved = 0usize;
    let mut rows = 0usize;
    let mut found: BTreeMap<String, usize> = BTreeMap::new();

    let mut prog_lines = prog_raw.lines().map(strip_cr);
    match prog_lines.next() {
        Some(ph) if ph == header => {}
        _ => mismatched += 1,
    }
    for line in prog_lines {
        rows += 1;
        let fields: Vec<&str> = line.split('\t').collect();
        if fields.len() != cols {
            mismatched += 1;
            continue;
        }
        *found.entry(row_key(&fields, a, b, c)).or_insert(0) += 1;

        let owner = fields[a];
        let proof = fields[b];
        let mut bad_row =
            is_invalid_value(owner) || is_invalid_value(proof) || !is_valid_proof_path(proof);
        if let Some(mc) = c {
            let mig = fields[mc];
            if !is_valid_migration_state(mig) || (is_python_path(fields[0]) && mig == "RETAINED") {
                bad_row = true;
            }
        }
        if bad_row {
            unresolved += 1;
        } else {
            proofs_needed.insert(proof.to_string());
        }
    }

    for (k, exp_count) in &expected {
        if found.get(k).copied().unwrap_or(0) != *exp_count {
            mismatched += 1;
        }
    }
    for k in found.keys() {
        if !expected.contains_key(k) {
            mismatched += 1;
        }
    }

    Ok(TableReport {
        table: table.to_string(),
        rows,
        mismatched,
        unresolved,
        ok: mismatched == 0 && unresolved == 0,
    })
}

fn verify_proof_file(progress_dir: &Path, rel: &str) -> bool {
    let proof_dir = progress_dir.join("proof");
    if let Ok(meta) = fs::symlink_metadata(&proof_dir) {
        if meta.file_type().is_symlink() {
            return false;
        }
    } else {
        return false;
    }
    let full = progress_dir.join(rel);
    let Ok(meta) = fs::symlink_metadata(&full) else {
        return false;
    };
    if !meta.file_type().is_file() || meta.len() == 0 {
        return false;
    }
    fs::read_to_string(&full).is_ok_and(|s| s.chars().any(|ch| !ch.is_whitespace()))
}

fn run() -> Result<bool, String> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        return Err(
            "Usage: hbllm-migration-check <audit_dir> <progress_dir> [--table <name>] [--json]"
                .to_string(),
        );
    }
    let audit_dir = PathBuf::from(&args[1]);
    let progress_dir = PathBuf::from(&args[2]);
    let mut selected: Vec<String> = Vec::new();
    let mut json_out = false;
    let mut i = 3;
    while i < args.len() {
        match args[i].as_str() {
            "--table" => {
                let name = args
                    .get(i + 1)
                    .ok_or_else(|| "--table requires a table name".to_string())?;
                selected.push(name.clone());
                i += 2;
            }
            "--json" => {
                json_out = true;
                i += 1;
            }
            other => return Err(format!("Unknown argument: {other}")),
        }
    }

    let tables: Vec<String> = if selected.is_empty() {
        ALL_TABLES.iter().map(|s| (*s).to_string()).collect()
    } else {
        selected
    };

    let mut proofs_needed = BTreeSet::new();
    let mut reports = Vec::with_capacity(tables.len());
    for table in &tables {
        let audit_path = audit_dir.join(format!("{table}.tsv"));
        let progress_path = progress_dir.join(format!("{table}.tsv"));
        reports.push(check_table(
            table,
            &audit_path,
            &progress_path,
            &mut proofs_needed,
        )?);
    }

    let mut missing_proofs = Vec::new();
    for rel in &proofs_needed {
        if !verify_proof_file(&progress_dir, rel) {
            missing_proofs.push(rel.clone());
        }
    }

    let ok = reports.iter().all(|r| r.ok) && missing_proofs.is_empty();
    let report = CheckReport {
        ok,
        tables: reports,
        missing_proofs,
    };
    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
        );
    } else {
        for r in &report.tables {
            println!(
                "{} mismatched: {} unresolved: {}",
                r.table, r.mismatched, r.unresolved
            );
        }
        for mp in &report.missing_proofs {
            println!("Missing or empty {mp}");
        }
        if report.ok {
            println!(
                "Structural checks passed. Review proofs and execute the release suite independently."
            );
        }
    }
    Ok(ok)
}

fn main() -> ExitCode {
    match run() {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1),
        Err(msg) => {
            eprintln!("ERROR: {msg}");
            ExitCode::from(2)
        }
    }
}
