//! Cross-process G20 publication barrier tests using the standalone `hcir-fixture-runner` binary.

use std::process::Command;

use hbllm_hcir_kernel::DerivedWorkTicket;

#[test]
fn g20_multiprocess_stale_worker_cannot_overwrite_newer_generation() {
    let dir = std::env::temp_dir().join(format!("hbllm_g20_mp_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let ledger = dir.join("publication.json");
    let bin = env!("CARGO_BIN_EXE_hcir-fixture-runner");

    let run = |args: &[&str]| -> String {
        let out = Command::new(bin).args(args).output().unwrap();
        assert!(
            out.status.success(),
            "cmd {:?} failed: {}",
            args,
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout).trim().to_string()
    };

    // Process A commits r2 ("replacement") and pauses after reading bytes.
    let t2_json = run(&[
        "pub-commit",
        ledger.to_str().unwrap(),
        "t1::w1::alice",
        "doc1",
        "replacement",
    ]);
    let t2: DerivedWorkTicket = serde_json::from_str(&t2_json).unwrap();
    assert_eq!(t2.generation, 1);

    // Independent Process B commits and publishes r3 ("sunflower").
    let t3_json = run(&[
        "pub-commit",
        ledger.to_str().unwrap(),
        "t1::w1::alice",
        "doc1",
        "sunflower",
    ]);
    assert_eq!(
        run(&[
            "pub-publish",
            ledger.to_str().unwrap(),
            &t3_json,
            "sunflower"
        ]),
        "Published"
    );

    // Duplicate retry of r3 returns DuplicateReceipt.
    assert_eq!(
        run(&[
            "pub-publish",
            ledger.to_str().unwrap(),
            &t3_json,
            "sunflower"
        ]),
        "DuplicateReceipt"
    );

    // Process A resumes and tries to publish stale r2 -> Superseded.
    assert_eq!(
        run(&[
            "pub-publish",
            ledger.to_str().unwrap(),
            &t2_json,
            "replacement"
        ]),
        "Superseded"
    );

    // Twice reopen in fresh processes and verify canonical + visible state.
    for _ in 0..2 {
        let status = run(&[
            "pub-status",
            ledger.to_str().unwrap(),
            "t1::w1::alice",
            "doc1",
        ]);
        assert_eq!(status, "live=sunflower visible=sunflower pending=0");
    }

    // Tombstone + recreation never reuses old ticket r3 across processes.
    let _tomb = run(&[
        "pub-tombstone",
        ledger.to_str().unwrap(),
        "t1::w1::alice",
        "doc1",
    ]);
    let t4_json = run(&[
        "pub-commit",
        ledger.to_str().unwrap(),
        "t1::w1::alice",
        "doc1",
        "recreated",
    ]);
    assert_eq!(
        run(&[
            "pub-publish",
            ledger.to_str().unwrap(),
            &t3_json,
            "sunflower"
        ]),
        "Superseded"
    );
    assert_eq!(
        run(&[
            "pub-publish",
            ledger.to_str().unwrap(),
            &t4_json,
            "recreated"
        ]),
        "Published"
    );
    assert_eq!(
        run(&[
            "pub-status",
            ledger.to_str().unwrap(),
            "t1::w1::alice",
            "doc1"
        ]),
        "live=recreated visible=recreated pending=0"
    );

    let _ = std::fs::remove_dir_all(&dir);
}
