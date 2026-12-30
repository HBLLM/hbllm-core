"""Architecture & integrity tests for `scripts/export_rust_conformance.py`."""

from __future__ import annotations

import json
import re
from pathlib import Path

from scripts.export_rust_conformance import (
    BUNDLE_SCHEMA_VERSION,
    EXPECTED_PACK_IDS,
    FORBIDDEN_HELDOUT_SUITES,
    export_conformance_bundle,
    main,
    verify_conformance_bundle,
)

HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def test_export_and_verify_quick_conformance_bundle(tmp_path: Path) -> None:
    bundle_dir = tmp_path / "bundle"
    manifest = export_conformance_bundle(out_dir=bundle_dir, profile="quick")

    assert manifest["schema_version"] == BUNDLE_SCHEMA_VERSION
    assert manifest["profile"] == "quick"
    assert len(manifest["seed_files"]) >= 4

    for seed in manifest["seed_files"]:
        seed_path = bundle_dir / seed["rel_path"]
        assert seed_path.is_file()
        assert HEX64_RE.match(seed["sha256"])
        assert HEX64_RE.match(seed["semantic_blake3"])

    pack_ids = tuple(p["pack_id"] for p in manifest["packs"])
    assert pack_ids == EXPECTED_PACK_IDS

    for pack in manifest["packs"]:
        assert pack["record_count"] >= 4
        pack_path = bundle_dir / pack["rel_path"]
        assert pack_path.is_file()
        lines = [ln for ln in pack_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines) == pack["record_count"]
        for raw_line in lines:
            parsed = json.loads(raw_line)
            assert isinstance(parsed["id"], str) and parsed["id"]
            assert isinstance(parsed["category"], str) and parsed["category"]

    # Held-Out Anti-Tamper Gate: sealed `heldout.yaml` must never appear
    suite_ids = {b["suite_id"] for b in manifest["benchmark_manifests"]}
    assert suite_ids.isdisjoint(FORBIDDEN_HELDOUT_SUITES)
    assert not (bundle_dir / "benchmarks" / "heldout.json").exists()
    assert not (bundle_dir / "benchmarks" / "heldout_v1_retired.json").exists()
    assert manifest["env_seed_snapshots"]["record_count"] >= 8

    ok, errors = verify_conformance_bundle(bundle_dir)
    assert ok is True, f"Expected clean verification, got errors: {errors}"
    assert errors == []


def test_verify_conformance_bundle_detects_tampering_and_heldout_leak(tmp_path: Path) -> None:
    bundle_dir = tmp_path / "bundle"
    manifest = export_conformance_bundle(out_dir=bundle_dir, profile="quick")

    # 1. Mutate a conformance JSONL pack and confirm SHA-256 verification fails closed
    first_pack = bundle_dir / manifest["packs"][0]["rel_path"]
    original_bytes = first_pack.read_bytes()
    first_pack.write_bytes(original_bytes + b"\n")

    ok_tampered, errors_tampered = verify_conformance_bundle(bundle_dir)
    assert ok_tampered is False
    assert any("SHA-256 mismatch" in err or "Byte-size mismatch" in err for err in errors_tampered)

    # Restore clean file and verify it passes again
    first_pack.write_bytes(original_bytes)
    assert verify_conformance_bundle(bundle_dir) == (True, [])

    # 2. Inject a forbidden heldout artifact and confirm anti-tamper gate rejects the bundle
    forbidden_file = bundle_dir / "benchmarks" / "heldout.json"
    forbidden_file.write_text("{}\n", encoding="utf-8")

    ok_leak, errors_leak = verify_conformance_bundle(bundle_dir)
    assert ok_leak is False
    assert any("Held-Out Anti-Tamper violation" in err for err in errors_leak)


def test_cli_export_and_verify_only_roundtrip(tmp_path: Path) -> None:
    cli_dir = tmp_path / "cli_bundle"
    rc_export = main(["--out-dir", str(cli_dir), "--profile", "quick"])
    assert rc_export == 0
    assert (cli_dir / "MANIFEST.json").is_file()

    rc_verify = main(["--out-dir", str(cli_dir), "--verify-only"])
    assert rc_verify == 0
