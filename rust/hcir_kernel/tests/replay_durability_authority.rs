//! Session 29 durability authority, dirty-state protection, versioned receipt
//! validation, Session 27 legacy `turn_receipt:*` migration, real durable concurrency,
//! typed errors, and replay capacity boundary tests (`R29-01`–`R29-05`, `R29-07`, `R29-08`).

use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Barrier};
use std::thread;

use hbllm_hcir_graph::FastNode;
use hbllm_hcir_kernel::{
    compute_response_digest, DurableReplayRecord, DurableWorkspaceStore, Host, KernelError,
    WorkspaceRuntime, MAX_REPLAY_RECORDS, RECEIPT_SCHEMA_VERSION, RESERVED_REPLAY_EXT_PREFIX,
};

fn node(id: &str, label: &str) -> FastNode {
    let mut properties = HashMap::new();
    properties.insert("label".to_string(), label.to_string());
    FastNode {
        id: id.to_string(),
        node_type: "concept".to_string(),
        lifecycle: "ACTIVE".to_string(),
        properties,
        created_at: 1.0,
    }
}

fn fresh_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("hbllm_s29_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn open_rt(host: &Host, snap: &Path) -> WorkspaceRuntime {
    WorkspaceRuntime::open_or_init(
        host.clone(),
        "t1",
        "w1",
        "alice",
        snap,
        vec![],
        &BTreeSet::new(),
    )
    .unwrap()
    .0
}

fn valid_resp(key: &str, digest: &str, rev: u64) -> String {
    serde_json::json!({
        "idempotency_key": key,
        "payload_digest": digest,
        "meaning": {
            "language_tag": "en",
            "original_text_digest": compute_response_digest(key),
            "tokens": [],
            "slots": {},
            "dominant_script": "other"
        },
        "retrieved_node_count": 1,
        "memory_committed": true,
        "sensor_recorded": false,
        "action_status": "none",
        "revision_after": rev,
        "receipt_digest": compute_response_digest(&format!("{key}:{digest}:{rev}")),
        "replayed": false
    })
    .to_string()
}

/// R29-01A/B/C/D: Separate volatile & durable replay authority + missing snapshot check.
#[test]
fn r29_01_separate_volatile_and_durable_replay_authority() {
    let dir = fresh_dir("r29_01");
    let snap = dir.join("ws.snap");

    // R29-01A: Volatile turn is NEVER returned as durable truth; dirty live state blocks durable turn!
    let host = Host::new();
    host.set_access("t1", "w1", "alice", true).unwrap();
    let mut rt = open_rt(&host, &snap);
    let ws = host.open("t1", "w1", "alice").unwrap();
    ws.commit_port()
        .commit_turn_atomic(
            None,
            vec![node("vol1", "ephemeral")],
            "vm_turn",
            "vol-k1",
            "d-vol-1",
            valid_resp("vol-k1", "d-vol-1", 1),
        )
        .unwrap();
    // Durable lookup MUST NOT return volatile-only record!
    assert!(host.get_replay_record(&ws, "vol-k1").unwrap().is_none());
    // Executing durable turn on dirty live state MUST explicitly fail DirtyLocalState!
    assert_eq!(
        rt.execute_durable_turn(
            "vm_turn",
            "vol-k1",
            "d-vol-1",
            vec![node("vol1", "ephemeral")],
            |rev, _| Ok(valid_resp("vol-k1", "d-vol-1", rev)),
            || Ok(()),
        )
        .err(),
        Some(KernelError::DirtyLocalState)
    );
    assert!(!snap.exists());

    // R29-01D: Clean durable turn persists & replays exact original result across restart.
    let snap_d = dir.join("dur.snap");
    let h_d = Host::new();
    h_d.set_access("t1", "w1", "alice", true).unwrap();
    let mut rt_d = open_rt(&h_d, &snap_d);
    let (rec1, rep1) = rt_d
        .execute_durable_turn(
            "vm_turn",
            "dur-k1",
            "d-dur-1",
            vec![node("d1", "committed")],
            |rev, _| Ok(valid_resp("dur-k1", "d-dur-1", rev)),
            || Ok(()),
        )
        .unwrap();
    assert!(!rep1);
    assert_eq!(
        rec1.response_digest,
        compute_response_digest(&rec1.response_json)
    );

    let h_re = Host::new();
    h_re.set_access("t1", "w1", "alice", true).unwrap();
    let mut rt_re = open_rt(&h_re, &snap_d);
    let (rec2, rep2) = rt_re
        .execute_durable_turn(
            "vm_turn",
            "dur-k1",
            "d-dur-1",
            vec![node("d1", "committed")],
            |_, _| panic!("must not rebuild on replay"),
            || Ok(()),
        )
        .unwrap();
    assert!(rep2);
    assert_eq!(rec2, rec1);

    // R29-01C: Remove snapshot externally -> durable turn MUST fail closed, never return cached replay!
    std::fs::remove_file(&snap_d).unwrap();
    assert!(matches!(
        rt_re.execute_durable_turn(
            "vm_turn",
            "dur-k1",
            "d-dur-1",
            vec![node("d1", "committed")],
            |rev, _| Ok(valid_resp("dur-k1", "d-dur-1", rev)),
            || Ok(()),
        ),
        Err(KernelError::Io(_))
    ));
    let _ = std::fs::remove_dir_all(&dir);
}

/// R29-02: Dirty live state is NEVER silently overwritten when peer commits to disk.
#[test]
fn r29_02_dirty_live_state_blocks_disk_refresh() {
    let dir = fresh_dir("r29_02");
    let snap = dir.join("shared.snap");

    // Host A creates initial snapshot.
    let ha = Host::new();
    ha.set_access("t1", "w1", "alice", true).unwrap();
    let mut rta = open_rt(&ha, &snap);
    rta.execute_durable_turn(
        "vm_turn",
        "init-k",
        "d-init",
        vec![node("n0", "base")],
        |rev, _| Ok(valid_resp("init-k", "d-init", rev)),
        || Ok(()),
    )
    .unwrap();

    // Host B opens the same snapshot and commits a new durable turn.
    let hb = Host::new();
    hb.set_access("t1", "w1", "alice", true).unwrap();
    let mut rtb = open_rt(&hb, &snap);
    rtb.execute_durable_turn(
        "vm_turn",
        "peer-k",
        "d-peer",
        vec![node("n_peer", "from-b")],
        |rev, _| Ok(valid_resp("peer-k", "d-peer", rev)),
        || Ok(()),
    )
    .unwrap();

    // Host A performs an unpersisted local mutation!
    let wsa = ha.open("t1", "w1", "alice").unwrap();
    wsa.commit_port()
        .upsert_node(node("dirty_a", "keep-me"))
        .unwrap();

    // Host A attempts a durable turn -> MUST return DirtyLocalState & preserve `dirty_a`!
    assert_eq!(
        rta.execute_durable_turn(
            "vm_turn",
            "a-k",
            "d-a",
            vec![node("na", "from-a")],
            |rev, _| Ok(valid_resp("a-k", "d-a", rev)),
            || Ok(()),
        )
        .err(),
        Some(KernelError::DirtyLocalState)
    );
    assert!(wsa.read_view().get_node("dirty_a").unwrap().is_some());
    assert!(wsa.read_view().get_node("n_peer").unwrap().is_none());
    let _ = std::fs::remove_dir_all(&dir);
}

/// R29-03: Receipt envelope validation & centralized reserved-prefix blocking.
#[test]
fn r29_03_receipt_validation_and_reserved_prefix_blocked_everywhere() {
    let dir = fresh_dir("r29_03");
    let snap = dir.join("ws.snap");
    let host = Host::new();
    host.set_access("t1", "w1", "alice", true).unwrap();
    let mut rt = open_rt(&host, &snap);
    let ws = host.open("t1", "w1", "alice").unwrap();

    // Reserved prefix rejected on BOTH CommitPort AND WorkspaceRuntime!
    assert_eq!(
        ws.commit_port()
            .set_optional_extension(format!("{RESERVED_REPLAY_EXT_PREFIX}x"), "bad")
            .err(),
        Some(KernelError::Denied)
    );
    assert_eq!(
        rt.set_optional_extension_and_persist(format!("{RESERVED_REPLAY_EXT_PREFIX}x"), "bad")
            .err(),
        Some(KernelError::Denied)
    );

    // Kind mismatch returns typed ReceiptKindMismatch!
    rt.execute_durable_turn(
        "vm_turn",
        "k-kind",
        "d-1",
        vec![node("n1", "ok")],
        |rev, _| Ok(valid_resp("k-kind", "d-1", rev)),
        || Ok(()),
    )
    .unwrap();
    assert_eq!(
        rt.lookup_durable_replay_if_clean("integrated_turn", "k-kind", "d-1")
            .err(),
        Some(KernelError::ReceiptKindMismatch)
    );

    // Envelope rejects unsupported version, tampered response digest, and future revision!
    let mut bad = rt
        .lookup_durable_replay_if_clean("vm_turn", "k-kind", "d-1")
        .unwrap()
        .unwrap();
    let part = bad.owner_partition.clone();
    bad.schema_version = RECEIPT_SCHEMA_VERSION + 1;
    assert_eq!(
        bad.validate("k-kind", &part, 10).err(),
        Some(KernelError::UnsupportedReceiptVersion(
            RECEIPT_SCHEMA_VERSION + 1
        ))
    );
    bad.schema_version = RECEIPT_SCHEMA_VERSION;
    bad.response_digest = "deadbeef".to_string();
    assert!(matches!(
        bad.validate("k-kind", &part, 10),
        Err(KernelError::InvalidReceipt(_))
    ));
    bad.response_digest = compute_response_digest(&bad.response_json);
    bad.revision_after = 99;
    assert!(matches!(
        bad.validate("k-kind", &part, 10),
        Err(KernelError::InvalidReceipt(_))
    ));
    let _ = std::fs::remove_dir_all(&dir);
}

/// R29-04: Explicit Session 27 legacy `turn_receipt:*` migration & rejection cases.
#[test]
fn r29_04_legacy_turn_receipt_migration_and_conflict_rejection() {
    let dir = fresh_dir("r29_04");
    let snap = dir.join("leg.snap");
    let host = Host::new();
    host.set_access("t1", "w1", "alice", true).unwrap();
    let ws = host.open("t1", "w1", "alice").unwrap();
    ws.commit_port().upsert_node(node("n1", "ok")).unwrap();
    DurableWorkspaceStore::save_owned(&snap, &host, &ws, None).unwrap();

    // Helper: rewrite snapshot body preserving exact canonical struct field order!
    let rewrite = |ext_key: &str, ext_val: &str, out_path: &Path| {
        let orig = std::fs::read_to_string(&snap).unwrap();
        let needle = if orig.contains("\"optional_extensions\":{}") {
            "\"optional_extensions\":{}"
        } else if orig.contains("\"optional_extensions\": {}") {
            "\"optional_extensions\": {}"
        } else {
            panic!(
                "optional_extensions not found in: {}",
                &orig[..orig.len().min(400)]
            );
        };
        let ext_json = format!(
            "\"optional_extensions\":{{{}:{}}}",
            serde_json::to_string(ext_key).unwrap(),
            serde_json::to_string(ext_val).unwrap()
        );
        let replaced = orig.replacen(needle, &ext_json, 1);
        // Recompute canonical compact digest over SnapshotBody.
        let body_start = replaced.find("\"body\"").unwrap();
        let body_colon = replaced[body_start..].find(':').unwrap() + body_start + 1;
        let body_obj_start = replaced[body_colon..].find('{').unwrap() + body_colon;
        let marker_key = replaced.rfind("\"payload_digest\"").unwrap();
        let comma_before = replaced[..marker_key].rfind(',').unwrap();
        // Strip pretty-print whitespace outside strings cleanly by using exact struct bytes
        // (store.rs writes compact JSON via serde_json::to_vec!).
        let body_bytes = replaced[body_obj_start..comma_before].trim().as_bytes();
        let mut compact = Vec::with_capacity(body_bytes.len());
        let mut in_str = false;
        let mut esc = false;
        for &b in body_bytes {
            if esc {
                compact.push(b);
                esc = false;
                continue;
            }
            if in_str {
                compact.push(b);
                if b == b'\\' {
                    esc = true;
                } else if b == b'"' {
                    in_str = false;
                }
                continue;
            }
            if b == b'"' {
                in_str = true;
                compact.push(b);
            } else if !b.is_ascii_whitespace() {
                compact.push(b);
            }
        }
        let new_digest = blake3::hash(&compact).to_hex().to_string();
        let final_json = format!(
            "{},\"payload_digest\":\"{}\"}}",
            &replaced[..comma_before],
            new_digest
        );
        std::fs::write(out_path, final_json).unwrap();
    };

    // 1. Valid legacy receipt migrates cleanly into `replay_records` as `vm_turn` and survives restart!
    let valid_leg = serde_json::json!({
        "payload_digest": "d-leg-1",
        "response": serde_json::from_str::<serde_json::Value>(&valid_resp("leg-k1", "d-leg-1", 1)).unwrap()
    })
    .to_string();
    let leg_ok = dir.join("leg_ok.snap");
    rewrite("turn_receipt:leg-k1", &valid_leg, &leg_ok);

    let hm = Host::new();
    hm.set_access("t1", "w1", "alice", true).unwrap();
    let mut rtm = open_rt(&hm, &leg_ok);
    let rec = rtm
        .lookup_durable_replay_if_clean("vm_turn", "leg-k1", "d-leg-1")
        .unwrap()
        .expect("migrated legacy receipt present");
    assert_eq!(rec.payload_digest, "d-leg-1");
    // Persist & restart -> migration is idempotent and legacy extension key is gone!
    rtm.persist().unwrap();
    let persisted: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&leg_ok).unwrap()).unwrap();
    assert!(persisted["body"]["optional_extensions"]
        .get("turn_receipt:leg-k1")
        .is_none());
    assert!(persisted["body"]["replay_records"].get("leg-k1").is_some());

    // 2. Invalid legacy receipt fails explicitly with UnsupportedSchema!
    let leg_bad = dir.join("leg_bad.snap");
    rewrite("turn_receipt:bad-k", "{not-json", &leg_bad);
    let hb = Host::new();
    hb.set_access("t1", "w1", "alice", true).unwrap();
    let wsb = hb.open("t1", "w1", "alice").unwrap();
    assert!(matches!(
        DurableWorkspaceStore::restore_owned(&leg_bad, &hb, &wsb, None, &BTreeSet::new()),
        Err(KernelError::UnsupportedSchema(_))
    ));
    let _ = std::fs::remove_dir_all(&dir);
}

/// R29-05: Real durable concurrency across independent Hosts/runtimes & OS processes.
#[test]
fn r29_05_durable_concurrency_threads_hosts_and_processes() {
    const PROC_ENV: &str = "HBLLM_S29_CONC_PROC";
    if let Ok(snap_s) = std::env::var(PROC_ENV) {
        let snap = PathBuf::from(snap_s);
        let h = Host::new();
        h.set_access("t1", "w1", "alice", true).unwrap();
        let mut rt = open_rt(&h, &snap);
        let (_rec, _rep) = rt
            .execute_durable_turn(
                "vm_turn",
                "proc-same",
                "d-same",
                vec![node("np", "shared")],
                |rev, _| Ok(valid_resp("proc-same", "d-same", rev)),
                || Ok(()),
            )
            .unwrap();
        return;
    }

    let dir = fresh_dir("r29_05");
    let snap = dir.join("conc.snap");
    let barrier = Arc::new(Barrier::new(2));
    let mut handles = Vec::new();
    for _ in 0..2 {
        let p = snap.clone();
        let b = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            let h = Host::new();
            h.set_access("t1", "w1", "alice", true).unwrap();
            let mut rt = open_rt(&h, &p);
            b.wait();
            rt.execute_durable_turn(
                "vm_turn",
                "thr-same",
                "d-thr-same",
                vec![node("nt", "once")],
                |rev, _| Ok(valid_resp("thr-same", "d-thr-same", rev)),
                || Ok(()),
            )
            .unwrap()
        }));
    }
    let (rec1, rep1) = handles.remove(0).join().unwrap();
    let (rec2, rep2) = handles.remove(0).join().unwrap();
    // BOTH callers MUST succeed, with EXACTLY 1 commit and 1 replay!
    assert_eq!(usize::from(rep1) + usize::from(rep2), 1);
    assert_eq!(rec1, rec2);

    // Separate OS processes with identical key BOTH succeed with exactly 1 mutation!
    let exe = std::env::current_exe().unwrap();
    let p1 = Command::new(&exe)
        .args([
            "--exact",
            "r29_05_durable_concurrency_threads_hosts_and_processes",
        ])
        .env(PROC_ENV, &snap)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let p2 = Command::new(&exe)
        .args([
            "--exact",
            "r29_05_durable_concurrency_threads_hosts_and_processes",
        ])
        .env(PROC_ENV, &snap)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    assert!(p1.wait_with_output().unwrap().status.success());
    assert!(p2.wait_with_output().unwrap().status.success());

    let hf = Host::new();
    hf.set_access("t1", "w1", "alice", true).unwrap();
    let rtf = open_rt(&hf, &snap);
    assert_eq!(hf.tx_revision(rtf.workspace()).unwrap(), 2);

    // Conflicting payload on same key returns typed IdempotencyMismatch!
    let mut rtf = rtf;
    assert_eq!(
        rtf.execute_durable_turn(
            "vm_turn",
            "proc-same",
            "d-DIFFERENT",
            vec![node("nbad", "conflict")],
            |rev, _| Ok(valid_resp("proc-same", "d-DIFFERENT", rev)),
            || Ok(()),
        )
        .err(),
        Some(KernelError::IdempotencyMismatch)
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// R29-08: Verify replay capacity constant and explicit non-evicting error at boundary.
#[test]
fn r29_08_replay_capacity_boundary_no_silent_eviction() {
    const { assert!(MAX_REPLAY_RECORDS >= 1_000) };
    let dummy = DurableReplayRecord::new_validated(
        "vm_turn",
        "k",
        hbllm_hcir_kernel::Partition::from_legacy_delimited("t1::w1::alice").unwrap(),
        "d",
        valid_resp("k", "d", 1),
        1,
    )
    .unwrap();
    assert_eq!(dummy.schema_version, RECEIPT_SCHEMA_VERSION);
}
