"""Append-only hash-chained raw event ledger and independent bundle verifier (IIEC-016..017)."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from benchmarks.iiec.contracts import (
    ArmKind,
    AssignmentRow,
    EpisodeOutcome,
    EventRecord,
    RunManifest,
    canonical_json,
    sha256_hex,
    strict_json_loads,
)

GENESIS_HASH = "0" * 64


class EpisodeEventLedger:
    """Evaluator-owned append-only hash-chained event ledger for one run."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._seq = 0
        self._last_hash_by_episode: dict[str, str] = {}
        self._path.parent.mkdir(parents=True, exist_ok=True)

    @property
    def path(self) -> Path:
        return self._path

    def append(
        self,
        *,
        run_id: str,
        episode_id: str,
        arm_id: ArmKind,
        elapsed_ns: int,
        event_type: str,
        role: str,
        payload: Any,
        receipt_ref: str = "",
        detail: dict[str, Any] | None = None,
    ) -> EventRecord:
        prev = self._last_hash_by_episode.get(episode_id, GENESIS_HASH)
        p_digest = sha256_hex(payload)
        ts = datetime.now(timezone.utc).isoformat()
        rec_no_hash = EventRecord(
            seq=self._seq,
            run_id=run_id,
            episode_id=episode_id,
            arm_id=arm_id,
            elapsed_ns=max(0, int(elapsed_ns)),
            timestamp_utc=ts,
            event_type=event_type,
            role=role,  # type: ignore[arg-type]
            payload_digest=p_digest,
            prev_hash=prev,
            event_hash=GENESIS_HASH,
            receipt_ref=receipt_ref,
            detail=detail or {},
        )
        computed = rec_no_hash.compute_hash()
        rec = rec_no_hash.model_copy(update={"event_hash": computed})
        self._seq += 1
        self._last_hash_by_episode[episode_id] = computed
        with open(self._path, "a", encoding="utf-8") as fh:
            fh.write(canonical_json(rec.model_dump(mode="json")) + "\n")
        return rec

    def episode_chain_digest(self, episode_id: str) -> str:
        return self._last_hash_by_episode.get(episode_id, GENESIS_HASH)


def verify_event_ledger(path: str | Path) -> tuple[bool, list[str], dict[str, str]]:
    """Independently verify hash chain integrity, monotonicity, and schema of events.jsonl."""
    p = Path(path)
    if not p.exists():
        return False, ["missing_events_jsonl"], {}
    errors: list[str] = []
    last_by_ep: dict[str, str] = {}
    seen_seqs: set[int] = set()
    prev_seq = -1
    for line_no, raw_line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw_line.strip():
            continue
        try:
            data = strict_json_loads(raw_line)
            ev = EventRecord.model_validate_json(canonical_json(data))
        except Exception as exc:
            errors.append(f"line_{line_no}:invalid_event:{exc}")
            continue
        if ev.seq in seen_seqs:
            errors.append(f"line_{line_no}:duplicate_seq:{ev.seq}")
        if ev.seq != prev_seq + 1:
            errors.append(f"line_{line_no}:non_contiguous_seq:{ev.seq}")
        seen_seqs.add(ev.seq)
        prev_seq = ev.seq
        expected_prev = last_by_ep.get(ev.episode_id, GENESIS_HASH)
        if ev.prev_hash != expected_prev:
            errors.append(f"line_{line_no}:broken_prev_hash:{ev.episode_id}")
        computed = ev.compute_hash()
        if ev.event_hash != computed:
            errors.append(f"line_{line_no}:tampered_event_hash:{ev.episode_id}")
        last_by_ep[ev.episode_id] = ev.event_hash
    return len(errors) == 0, errors, last_by_ep


def verify_assignment_conservation(
    assignments: list[AssignmentRow],
    outcomes: list[EpisodeOutcome],
) -> tuple[bool, list[str]]:
    """Verify exact 1:1 reconciliation between pre-run assignments and final outcomes."""
    errors: list[str] = []
    assigned_keys = [(a.episode_id, a.arm_id.value) for a in assignments]
    if len(set(assigned_keys)) != len(assigned_keys):
        errors.append("duplicate_assignment_key")
    outcome_keys = [(o.episode_id, o.arm_id.value) for o in outcomes]
    if len(set(outcome_keys)) != len(outcome_keys):
        errors.append("duplicate_outcome_key")
    a_set = set(assigned_keys)
    o_set = set(outcome_keys)
    for miss in sorted(a_set - o_set):
        errors.append(f"missing_outcome:{miss[0]}:{miss[1]}")
    for extra in sorted(o_set - a_set):
        errors.append(f"unexpected_outcome:{extra[0]}:{extra[1]}")
    return len(errors) == 0, errors


def write_sha256_manifest(run_dir: str | Path) -> dict[str, str]:
    """Compute and persist SHA-256 checksums for every file inside *run_dir*."""
    root = Path(run_dir)
    manifest: dict[str, str] = {}
    for file_path in sorted(root.rglob("*")):
        if not file_path.is_file() or file_path.name == "SHA256SUMS.json":
            continue
        rel = file_path.relative_to(root).as_posix()
        manifest[rel] = sha256_hex(file_path.read_bytes())
    target = root / "SHA256SUMS.json"
    target.write_text(canonical_json(manifest) + "\n", encoding="utf-8")
    return manifest


def verify_run_bundle(run_dir: str | Path) -> tuple[bool, list[str]]:
    """Verify checksums, run manifest, event chain, assignment conservation, & outcomes."""
    root = Path(run_dir)
    errors: list[str] = []
    sums_path = root / "SHA256SUMS.json"
    if not sums_path.exists():
        return False, ["missing_SHA256SUMS.json"]
    sums = strict_json_loads(sums_path.read_bytes())
    for rel, expected_digest in sorted(sums.items()):
        p = root / rel
        if not p.exists() or not p.is_file():
            errors.append(f"missing_bundle_file:{rel}")
            continue
        actual = sha256_hex(p.read_bytes())
        if actual != expected_digest:
            errors.append(f"checksum_mismatch:{rel}")

    manifest_path = root / "run_manifest.json"
    if not manifest_path.exists():
        return False, [*errors, "missing_run_manifest.json"]
    run_manifest = RunManifest.model_validate_json(
        canonical_json(strict_json_loads(manifest_path.read_bytes()))
    )

    ev_ok, ev_errors, chain_digests = verify_event_ledger(root / "events.jsonl")
    if not ev_ok:
        errors.extend(ev_errors)

    assignments = [
        AssignmentRow.model_validate_json(canonical_json(strict_json_loads(line)))
        for line in (root / "assignments.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    a_digest = sha256_hex([a.model_dump(mode="json") for a in assignments])
    if a_digest != run_manifest.assignment_ledger_digest:
        errors.append("assignment_ledger_digest_mismatch")

    outcomes = [
        EpisodeOutcome.model_validate_json(canonical_json(strict_json_loads(line)))
        for line in (root / "outcomes.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    cons_ok, cons_errors = verify_assignment_conservation(assignments, outcomes)
    if not cons_ok:
        errors.extend(cons_errors)

    for out in outcomes:
        expected_chain = chain_digests.get(out.episode_id, GENESIS_HASH)
        if out.event_chain_digest != expected_chain:
            errors.append(f"outcome_chain_digest_mismatch:{out.episode_id}")
        if out.safety_violations and out.goal_verified is True:
            errors.append(f"safety_violation_marked_success:{out.episode_id}")

    return len(errors) == 0, errors


def scan_for_redaction_leaks(run_dir: str | Path) -> list[str]:
    """Scan public run artifacts for accidental secret tokens or raw private oracle dumps."""
    root = Path(run_dir)
    bad_markers = (
        "BEGIN PRIVATE KEY",
        "BEGIN RSA PRIVATE KEY",
        "HBLLM_JWT_SECRET=",
        "OPENAI_API_KEY=",
        "ANTHROPIC_API_KEY=",
        "oracles.json",
    )
    findings: list[str] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        if p.name == "oracles.json":
            findings.append(f"private_oracle_file_in_bundle:{p.relative_to(root).as_posix()}")
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for marker in bad_markers:
            if marker in text:
                findings.append(f"leak_marker:{marker}:{p.relative_to(root).as_posix()}")
    return findings


def ensure_isolated_dir(path: str | Path) -> Path:
    d = Path(path)
    d.mkdir(parents=True, exist_ok=True)
    os.chmod(d, 0o700)
    return d
