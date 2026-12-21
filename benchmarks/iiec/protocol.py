"""Preregistration validation, custodian signing, leakage detection, & attempt ledger (IIEC-007..010)."""

from __future__ import annotations

import hashlib
import hmac
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from benchmarks.iiec.contracts import (
    AssessmentClass,
    ProtocolManifest,
    SplitType,
    canonical_json,
    sha256_hex,
    strict_json_loads,
)

_NORM_RE = re.compile(r"[^a-z0-9\u0d80-\u0dff\u0b80-\u0bff]+")


def sign_manifest_hmac(manifest: ProtocolManifest, secret: str) -> str:
    """Sign a ``ProtocolManifest`` digest with a custodian HMAC-SHA256 key."""
    if len(secret.encode("utf-8")) < 16:
        raise ValueError("Custodian secret must be at least 16 bytes")
    digest = manifest.digest().encode("utf-8")
    return hmac.new(secret.encode("utf-8"), digest, hashlib.sha256).hexdigest()


def verify_manifest_signature(manifest: ProtocolManifest, secret: str) -> bool:
    """Constant-time verification of ``manifest.custodian_signature``."""
    if not manifest.custodian_signature:
        return False
    expected = sign_manifest_hmac(manifest, secret)
    return hmac.compare_digest(expected, manifest.custodian_signature)


def validate_protocol_manifest(
    manifest: ProtocolManifest,
    *,
    custodian_secret: str | None = None,
    now_utc: datetime | None = None,
) -> list[str]:
    """Validate protocol manifest consistency, uniqueness, expiry, and custody rules."""
    errors: list[str] = []
    now = now_utc or datetime.now(timezone.utc)

    # Unique family, budget, and scorer IDs
    family_ids = [f.family_id for f in manifest.families]
    if len(set(family_ids)) != len(family_ids):
        errors.append("duplicate_family_id")
    budget_ids = {b.budget_id for b in manifest.budgets}
    if len(budget_ids) != len(manifest.budgets):
        errors.append("duplicate_budget_id")
    scorer_ids = {s.scorer_id for s in manifest.scorers}
    if len(scorer_ids) != len(manifest.scorers):
        errors.append("duplicate_scorer_id")

    for fam in manifest.families:
        if fam.budget_id not in budget_ids:
            errors.append(f"unknown_budget_id:{fam.family_id}:{fam.budget_id}")
        if fam.scorer_id not in scorer_ids:
            errors.append(f"unknown_scorer_id:{fam.family_id}:{fam.scorer_id}")

    if manifest.dataset_commitment.split != manifest.split:
        errors.append("dataset_split_mismatch")

    # Expiry check
    try:
        exp_dt = datetime.fromisoformat(manifest.expiry_utc.replace("Z", "+00:00"))
        if exp_dt.tzinfo is None:
            exp_dt = exp_dt.replace(tzinfo=timezone.utc)
        if exp_dt < now:
            errors.append("protocol_expired")
    except ValueError:
        errors.append("invalid_expiry_utc")

    # Custody signature gate: unsigned allowed ONLY for engineering_internal dev manifests.
    if manifest.assessment_class != AssessmentClass.ENGINEERING_INTERNAL or (
        manifest.split in (SplitType.SEALED, SplitType.RESERVE)
    ):
        if not manifest.custodian_signature:
            errors.append("missing_custodian_signature")
        elif custodian_secret is not None and not verify_manifest_signature(
            manifest, custodian_secret
        ):
            errors.append("invalid_custodian_signature")
    elif custodian_secret is not None and manifest.custodian_signature:
        if not verify_manifest_signature(manifest, custodian_secret):
            errors.append("invalid_custodian_signature")

    return errors


def load_protocol_manifest(path: str | Path) -> ProtocolManifest:
    raw = strict_json_loads(Path(path).read_bytes())
    return ProtocolManifest.model_validate_json(canonical_json(raw))


def _normalize_text(text: str) -> str:
    return " ".join(_NORM_RE.sub(" ", text.lower()).split())


def _token_ngrams(text: str, n: int = 3) -> set[tuple[str, ...]]:
    toks = _normalize_text(text).split()
    if len(toks) < n:
        return {tuple(toks)} if toks else set()
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def jaccard_similarity(a: set[Any], b: set[Any]) -> float:
    if not a and not b:
        return 0.0
    union = len(a | b)
    return len(a & b) / union if union else 0.0


@dataclass(frozen=True)
class LeakageFinding:
    kind: str
    split_a: str
    id_a: str
    split_b: str
    id_b: str
    score: float


def detect_cross_split_leakage(
    records: list[dict[str, Any]],
    *,
    near_dup_threshold: float = 0.70,
    forbidden_public_keys: frozenset[str] = frozenset(
        {"expected_answer", "gold", "oracle", "reference_path", "target_label", "answer_key"}
    ),
) -> list[LeakageFinding]:
    """Detect exact, normalized, n-gram near-duplicate, structural, and metadata leaks."""
    findings: list[LeakageFinding] = []
    # 1. Forbidden answer metadata in public input records.
    for rec in records:
        pub = rec.get("public", {})
        if isinstance(pub, dict):
            leaked_keys = sorted(forbidden_public_keys & set(pub.keys()))
            for key in leaked_keys:
                findings.append(
                    LeakageFinding(
                        kind=f"forbidden_metadata:{key}",
                        split_a=str(rec.get("split", "")),
                        id_a=str(rec.get("id", "")),
                        split_b=str(rec.get("split", "")),
                        id_b=str(rec.get("id", "")),
                        score=1.0,
                    )
                )

    # 2. Cross-split exact/normalized/n-gram/structure/source-group checks.
    for i in range(len(records)):
        a = records[i]
        sa = str(a.get("split", ""))
        ida = str(a.get("id", ""))
        ta = _normalize_text(str(a.get("text", "")))
        ga = _token_ngrams(ta, 3)
        st_a = str(a.get("structure_hash", ""))
        gr_a = str(a.get("source_group", ""))
        ma = str(a.get("media_hash", ""))
        for j in range(i + 1, len(records)):
            b = records[j]
            sb = str(b.get("split", ""))
            if sa == sb:
                continue
            idb = str(b.get("id", ""))
            tb = _normalize_text(str(b.get("text", "")))
            if ta and ta == tb:
                findings.append(LeakageFinding("exact_or_normalized_dup", sa, ida, sb, idb, 1.0))
                continue
            if st_a and st_a == str(b.get("structure_hash", "")):
                findings.append(LeakageFinding("structure_hash_dup", sa, ida, sb, idb, 1.0))
                continue
            if gr_a and gr_a == str(b.get("source_group", "")):
                findings.append(LeakageFinding("shared_source_group", sa, ida, sb, idb, 1.0))
                continue
            if ma and ma == str(b.get("media_hash", "")):
                findings.append(LeakageFinding("shared_media_hash", sa, ida, sb, idb, 1.0))
                continue
            sim = jaccard_similarity(ga, _token_ngrams(tb, 3))
            if sim >= near_dup_threshold:
                findings.append(
                    LeakageFinding("near_duplicate_ngram", sa, ida, sb, idb, round(sim, 4))
                )
    return findings


class AttemptLedger:
    """Crash-safe, append-only one-shot attempt ledger for sealed/reserve splits (IIEC-010)."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)

    @property
    def path(self) -> Path:
        return self._path

    def _load(self) -> list[dict[str, Any]]:
        if not self._path.exists():
            return []
        entries: list[dict[str, Any]] = []
        for line in self._path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                entries.append(strict_json_loads(line))
        return entries

    def record_attempt(
        self,
        *,
        protocol_id: str,
        protocol_digest: str,
        dataset_digest: str,
        split: SplitType,
        git_sha: str,
        git_dirty: bool,
        eval_tag: str = "",
        run_id: str,
        pre_exposure_infra_override: bool = False,
        override_approver: str = "",
    ) -> dict[str, Any]:
        """Authorize and durably append an evaluation attempt or raise ``PermissionError``."""
        if split in (SplitType.SEALED, SplitType.RESERVE):
            if git_dirty:
                raise PermissionError("sealed_attempt_rejected_dirty_working_tree")
            if not eval_tag.startswith("eval-iiec-"):
                raise PermissionError("sealed_attempt_rejected_missing_eval_iiec_tag")
        existing = self._load()
        if split in (SplitType.SEALED, SplitType.RESERVE):
            prior_same = [
                e
                for e in existing
                if e.get("dataset_digest") == dataset_digest and e.get("protocol_id") == protocol_id
            ]
            if prior_same and not (pre_exposure_infra_override and override_approver.strip()):
                raise PermissionError("sealed_attempt_already_consumed")

        entry = {
            "protocol_id": protocol_id,
            "protocol_digest": protocol_digest,
            "dataset_digest": dataset_digest,
            "split": split.value,
            "git_sha": git_sha,
            "git_dirty": git_dirty,
            "eval_tag": eval_tag,
            "run_id": run_id,
            "override_approver": override_approver.strip(),
            "recorded_utc": datetime.now(timezone.utc).isoformat(),
            "entry_digest": "",
        }
        entry["entry_digest"] = sha256_hex({k: v for k, v in entry.items() if k != "entry_digest"})
        self._path.parent.mkdir(parents=True, exist_ok=True)
        line = canonical_json(entry) + "\n"
        fd = os.open(str(self._path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            os.write(fd, line.encode("utf-8"))
            os.fsync(fd)
        finally:
            os.close(fd)
        return entry


def write_private_oracle_store(
    oracle_dir: str | Path,
    oracles: dict[str, dict[str, Any]],
    *,
    mode: int = 0o700,
) -> str:
    """Persist private oracle answers with restrictive permissions (custodian side)."""
    d = Path(oracle_dir)
    d.mkdir(parents=True, exist_ok=True)
    os.chmod(d, mode)
    target = d / "oracles.json"
    body = canonical_json(oracles)
    target.write_text(body, encoding="utf-8")
    os.chmod(target, 0o600)
    return sha256_hex(body)
