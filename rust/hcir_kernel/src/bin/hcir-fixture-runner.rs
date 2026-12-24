//! Standalone zero-Python M1 fixture runner binary (`hcir-fixture-runner`).
//!
//! Usage:
//!   hcir-fixture-runner init <snapshot_path>
//!   hcir-fixture-runner verify <snapshot_path> <expected_hash>

use std::collections::HashMap;
use std::env;
use std::path::Path;
use std::process::ExitCode;

use hbllm_hcir_graph::{FastEdge, FastNode};
use hbllm_hcir_kernel::{
    DerivedWorkTicket, DurablePublicationStore, DurableWorkspaceStore, Host, KernelError,
    ProjectionKind, PublicationLedger, PublishOutcome, ReadView,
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

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        eprintln!("Usage: hcir-fixture-runner <init|verify> <snapshot_path> [expected_hash]");
        return ExitCode::from(2);
    }

    let cmd = args[1].as_str();
    let path = Path::new(&args[2]);

    match cmd {
        "init" => {
            let host = Host::new();
            host.set_access("local", "default", "owner", true).unwrap();
            let ws = host.open("local", "default", "owner").unwrap();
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

            // Stale CAS write must be rejected.
            let stale_res =
                commit.commit_if_hash_matches(&base_hash, ws.read_view().snapshot().unwrap());
            assert_eq!(stale_res, Err(KernelError::StaleRevision));

            // Branch rollback leaves committed hash unchanged.
            let rollback_res: Result<((), String), KernelError> = commit.in_branch(|g| {
                *g = g.with_node_added(make_node("temp", "scratch", "discard"));
                Err(KernelError::Conflict)
            });
            assert_eq!(rollback_res, Err(KernelError::Conflict));
            assert_eq!(ws.read_view().canonical_hash().unwrap(), after_edge);

            // G20: stale r2 cannot overwrite published r3.
            let local_key = "5:local7:default5:owner";
            let mut pub_ledger = PublicationLedger::new();
            let t2 = pub_ledger
                .commit_document(
                    local_key,
                    "doc1",
                    "replacement",
                    "v1",
                    ProjectionKind::SearchIndex,
                )
                .unwrap();
            let t3 = pub_ledger
                .commit_document(
                    local_key,
                    "doc1",
                    "sunflower",
                    "v1",
                    ProjectionKind::SearchIndex,
                )
                .unwrap();
            assert_eq!(
                pub_ledger.publish_projection(&t3, "sunflower"),
                PublishOutcome::Published
            );
            assert_eq!(
                pub_ledger.publish_projection(&t2, "replacement"),
                PublishOutcome::Superseded
            );

            let saved_hash = DurableWorkspaceStore::save(path, &host, &ws, &pub_ledger).unwrap();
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
            host.set_access("local", "default", "owner", true).unwrap();
            let ws = host.open("local", "default", "owner").unwrap();
            let (loaded_hash, ledger) = DurableWorkspaceStore::load_into(path, &host, &ws).unwrap();

            if loaded_hash != expected {
                eprintln!("hash mismatch: expected={expected} actual={loaded_hash}");
                return ExitCode::from(1);
            }
            let doc = ledger.get("5:local7:default5:owner", "doc1").unwrap();
            assert_eq!(doc.live_payload.as_deref(), Some("sunflower"));
            assert!(doc.pending.is_none());
            assert_eq!(
                doc.visible.as_ref().map(|v| v.payload.as_str()),
                Some("sunflower")
            );
            assert_eq!(read_node_count(&ws.read_view()).unwrap(), 2);
            println!("OK {loaded_hash}");
            ExitCode::SUCCESS
        }
        "pub-commit" => {
            if args.len() < 6 {
                eprintln!("pub-commit requires <ledger_path> <partition> <doc_id> <payload>");
                return ExitCode::from(2);
            }
            let ticket = DurablePublicationStore::commit_document(
                path,
                &args[3],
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
            let outcome = DurablePublicationStore::publish(path, &ticket, &args[4]).unwrap();
            println!("{outcome:?}");
            ExitCode::SUCCESS
        }
        "pub-tombstone" => {
            if args.len() < 5 {
                eprintln!("pub-tombstone requires <ledger_path> <partition> <doc_id>");
                return ExitCode::from(2);
            }
            let gen = DurablePublicationStore::commit_tombstone(path, &args[3], &args[4]).unwrap();
            println!("{gen}");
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
            let ledger = DurablePublicationStore::load(path).unwrap();
            let pending = ledger.pending_count(&args[3]);
            match ledger.get(&args[3], &args[4]) {
                Some(doc) => {
                    let live = doc.live_payload.as_deref().unwrap_or("NONE");
                    let vis = ledger
                        .get_visible(&args[3], &args[4])
                        .map(|v| v.payload.as_str())
                        .unwrap_or("NONE");
                    println!("live={live} visible={vis} pending={pending}");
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
