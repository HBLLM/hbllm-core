//! Standalone zero-Python M1 fixture runner binary (`hcir-fixture-runner`).
//!
//! Uses workspace-authorized `*_for_ws` publication and recovery APIs exclusively.

use std::collections::{BTreeSet, HashMap};
use std::env;
use std::path::Path;
use std::process::ExitCode;

use hbllm_hcir_graph::{FastEdge, FastNode};
use hbllm_hcir_kernel::{
    DerivedWorkTicket, DurableIndexReceipt, DurablePublicationStore, DurableWorkspaceStore, Host,
    KernelError, Partition, ProjectionKind, ReadView, WorkspaceHandle,
};

fn make_node(id: &str, node_type: &str, label: &str) -> FastNode {
    let mut properties = HashMap::new();
    properties.insert("label".to_string(), label.to_string());
    FastNode {
        id: id.to_string(),
        node_type: node_type.to_string(),
        lifecycle: "ACTIVE".to_string(),
        properties,
        created_at: 1.0,
    }
}

fn read_node_count(view: &ReadView) -> Result<usize, KernelError> {
    view.node_count()
}

fn open_ws(host: &Host, legacy_partition: &str) -> WorkspaceHandle {
    let p = Partition::from_legacy_delimited(legacy_partition)
        .expect("invalid legacy partition specifier (expected tenant::workspace::principal)");
    host.set_access(p.tenant_id(), p.workspace_id(), p.principal_id(), true)
        .unwrap();
    host.open(p.tenant_id(), p.workspace_id(), p.principal_id())
        .unwrap()
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        eprintln!("Usage: hcir-fixture-runner <init|verify|pub-*> <path> ...");
        return ExitCode::from(2);
    }

    let cmd = args[1].as_str();
    let path = Path::new(&args[2]);

    match cmd {
        "init" => {
            let host = Host::new();
            let ws = open_ws(&host, "local::default::owner");
            let commit = ws.commit_port();

            let base_hash = commit
                .upsert_node(make_node("n1", "concept", "alpha"))
                .unwrap();
            commit
                .upsert_node(make_node("n2", "concept", "beta"))
                .unwrap();
            let after_edge = commit
                .upsert_edge(FastEdge {
                    id: "e1".to_string(),
                    edge_type: "relates".to_string(),
                    sources: vec!["n1".to_string()],
                    targets: vec!["n2".to_string()],
                    weight: 1.0,
                    properties: HashMap::new(),
                    created_at: 2.0,
                })
                .unwrap();

            let stale_res =
                commit.commit_if_hash_matches(&base_hash, ws.read_view().snapshot().unwrap());
            assert_eq!(stale_res, Err(KernelError::StaleRevision));

            let rollback_res: Result<((), String), KernelError> = commit.in_branch(|g| {
                *g = g.with_node_added(make_node("temp", "scratch", "discard"));
                Err(KernelError::Conflict)
            });
            assert_eq!(rollback_res, Err(KernelError::Conflict));
            assert_eq!(ws.read_view().canonical_hash().unwrap(), after_edge);

            let (saved_hash, _digest) =
                DurableWorkspaceStore::save_owned(path, &host, &ws, None).unwrap();
            assert_eq!(saved_hash, after_edge);
            assert_eq!(read_node_count(&ws.read_view()).unwrap(), 2);
            println!("{saved_hash}");
            ExitCode::SUCCESS
        }
        "verify" => {
            if args.len() < 4 {
                eprintln!("verify requires <expected_hash>");
                return ExitCode::from(2);
            }
            let expected = args[3].as_str();
            let host = Host::new();
            let ws = open_ws(&host, "local::default::owner");
            let (loaded_hash, _digest, tx_rev) =
                DurableWorkspaceStore::restore_owned(path, &host, &ws, None, &BTreeSet::new())
                    .unwrap();

            if loaded_hash != expected {
                eprintln!("hash mismatch: expected={expected} actual={loaded_hash}");
                return ExitCode::from(1);
            }
            assert!(tx_rev >= 3);
            assert!(host.pending_tickets(&ws).unwrap().is_empty());
            assert_eq!(read_node_count(&ws.read_view()).unwrap(), 2);
            println!("OK {loaded_hash}");
            ExitCode::SUCCESS
        }
        "pub-commit" => {
            if args.len() < 6 {
                eprintln!("pub-commit requires <ledger_path> <partition> <doc_id> <payload>");
                return ExitCode::from(2);
            }
            let host = Host::new();
            let ws = open_ws(&host, &args[3]);
            let ticket = DurablePublicationStore::commit_document_for_ws(
                path,
                &host,
                &ws,
                &args[4],
                &args[5],
                "v1",
                ProjectionKind::SearchIndex,
            )
            .unwrap();
            println!("{}", serde_json::to_string(&ticket).unwrap());
            ExitCode::SUCCESS
        }
        "pub-publish" => {
            if args.len() < 5 {
                eprintln!("pub-publish requires <ledger_path> <ticket_json> <rendered_payload>");
                return ExitCode::from(2);
            }
            let ticket: DerivedWorkTicket = serde_json::from_str(&args[3]).unwrap();
            let host = Host::new();
            // Recover target partition from CLI arg if provided, otherwise default test partition.
            let part_spec = args.get(5).map(String::as_str).unwrap_or("t1::w1::alice");
            let ws = open_ws(&host, part_spec);
            let artifact_path = path.with_extension("proj.json");
            let outcome = DurablePublicationStore::execute_coordinated_publish_for_ws(
                path,
                &host,
                &ws,
                &ticket,
                &args[4],
                |t| {
                    let bytes = args[4].as_bytes();
                    std::fs::write(&artifact_path, bytes)
                        .map_err(|e| KernelError::Io(e.to_string()))?;
                    DurableIndexReceipt::from_persisted_file_for_adapter(
                        "fixture-runner/1.0",
                        t,
                        &args[4],
                        &artifact_path,
                    )
                },
            )
            .unwrap();
            println!("{outcome:?}");
            ExitCode::SUCCESS
        }
        "pub-crash-after-index" => {
            if args.len() < 7 {
                eprintln!(
                    "pub-crash-after-index requires <ledger_path> <artifact_path> <partition> <doc_id> <payload>"
                );
                return ExitCode::from(2);
            }
            let artifact_path = Path::new(&args[3]);
            let host = Host::new();
            let ws = open_ws(&host, &args[4]);
            let _ticket = DurablePublicationStore::commit_document_for_ws(
                path,
                &host,
                &ws,
                &args[5],
                &args[6],
                "v1",
                ProjectionKind::SearchIndex,
            )
            .unwrap();
            std::fs::write(artifact_path, args[6].as_bytes()).unwrap();
            std::process::abort();
        }
        "pub-recover" => {
            if args.len() < 5 {
                eprintln!("pub-recover requires <ledger_path> <artifact_path> <partition>");
                return ExitCode::from(2);
            }
            let artifact_path = Path::new(&args[3]);
            let host = Host::new();
            let ws = open_ws(&host, &args[4]);
            let recovered =
                DurablePublicationStore::recover_pending_for_ws(path, &host, &ws, |t, payload| {
                    let bytes = payload.as_bytes();
                    std::fs::write(artifact_path, bytes)
                        .map_err(|e| KernelError::Io(e.to_string()))?;
                    DurableIndexReceipt::from_persisted_file_for_adapter(
                        "fixture-runner/1.0",
                        t,
                        payload,
                        artifact_path,
                    )
                })
                .unwrap();
            println!("{recovered}");
            ExitCode::SUCCESS
        }
        "pub-tombstone" => {
            if args.len() < 5 {
                eprintln!("pub-tombstone requires <ledger_path> <partition> <doc_id>");
                return ExitCode::from(2);
            }
            let host = Host::new();
            let ws = open_ws(&host, &args[3]);
            let gen = DurablePublicationStore::commit_tombstone_for_ws(path, &host, &ws, &args[4])
                .unwrap();
            println!("{gen}");
            ExitCode::SUCCESS
        }
        "pub-clean-deletes" => {
            if args.len() < 4 {
                eprintln!("pub-clean-deletes requires <ledger_path> <partition>");
                return ExitCode::from(2);
            }
            let host = Host::new();
            let ws = open_ws(&host, &args[3]);
            let artifact_path = path.with_extension("proj.json");
            let pending =
                DurablePublicationStore::pending_deletion_tickets_for_ws(path, &host, &ws).unwrap();
            let mut cleaned = 0usize;
            for ticket in pending {
                let target_id = artifact_path.to_string_lossy().to_string();
                let out = DurablePublicationStore::execute_coordinated_delete_for_ws(
                    path,
                    &host,
                    &ws,
                    &ticket,
                    "fixture-runner/1.0",
                    &target_id,
                    |t| {
                        if artifact_path.exists() {
                            std::fs::remove_file(&artifact_path)
                                .map_err(|e| KernelError::Io(e.to_string()))?;
                        }
                        let absent = !artifact_path.exists();
                        hbllm_hcir_kernel::DurableDeletionReceipt::from_verified_absence(
                            "fixture-runner/1.0",
                            &target_id,
                            t,
                            Some(&artifact_path),
                            absent,
                        )
                    },
                )
                .unwrap();
                if out == hbllm_hcir_kernel::PublishOutcome::Published {
                    cleaned += 1;
                }
            }
            println!("{cleaned}");
            ExitCode::SUCCESS
        }
        "pub-lock-hold" => {
            if args.len() < 4 {
                eprintln!("pub-lock-hold requires <ledger_path> <ready_file>");
                return ExitCode::from(2);
            }
            let lock_path = path.with_extension("lock");
            if let Some(parent) = lock_path.parent() {
                std::fs::create_dir_all(parent).unwrap();
            }
            let file = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(false)
                .open(&lock_path)
                .unwrap();
            file.lock().unwrap();
            std::fs::write(&args[3], b"LOCKED").unwrap();
            loop {
                std::thread::sleep(std::time::Duration::from_secs(60));
            }
        }
        "pub-status" => {
            if args.len() < 5 {
                eprintln!("pub-status requires <ledger_path> <partition> <doc_id>");
                return ExitCode::from(2);
            }
            let host = Host::new();
            let ws = open_ws(&host, &args[3]);
            let p = Partition::from_legacy_delimited(&args[3]).unwrap();
            let pkey = p.canonical_id();
            let ledger = DurablePublicationStore::load(path).unwrap();
            let pending = DurablePublicationStore::pending_tickets_for_ws(path, &host, &ws)
                .unwrap()
                .len();
            let vis = DurablePublicationStore::get_visible_for_ws(
                path,
                &host,
                &ws,
                &args[4],
                &ProjectionKind::SearchIndex,
            )
            .unwrap();
            match ledger.get(&pkey, &args[4]) {
                Some(doc) => {
                    let live = doc.live_payload.as_deref().unwrap_or("NONE");
                    let vis_str = vis.as_ref().map(|v| v.payload.as_str()).unwrap_or("NONE");
                    println!("live={live} visible={vis_str} pending={pending}");
                }
                None => println!("live=NONE visible=NONE pending={pending}"),
            }
            ExitCode::SUCCESS
        }
        other => {
            eprintln!("Unknown command: {other}");
            ExitCode::from(2)
        }
    }
}
