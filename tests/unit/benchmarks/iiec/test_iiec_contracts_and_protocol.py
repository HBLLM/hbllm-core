"""Unit tests for IIEC contracts, protocol validation, leakage detection, & IIEC-004 revocation."""

from __future__ import annotations

import json
import stat
from datetime import datetime, timezone
from pathlib import Path

import pytest

from benchmarks.iiec.contracts import (
    ArmKind,
    AssessmentClass,
    BudgetProfile,
    DatasetCommitment,
    FamilySpec,
    ProtocolManifest,
    ScorerSpec,
    SplitType,
    canonical_json,
    strict_json_loads,
)
from benchmarks.iiec.protocol import (
    AttemptLedger,
    detect_cross_split_leakage,
    sign_manifest_hmac,
    validate_protocol_manifest,
    write_private_oracle_store,
)
from hbllm.serving.routes.tasks import (
    clear_trusted_capabilities,
    load_trusted_capabilities_from_file,
    resolve_trusted_capability,
    revoke_trusted_capability,
)


def _sample_manifest(
    *,
    assessment_class: AssessmentClass = AssessmentClass.ENGINEERING_INTERNAL,
    split: SplitType = SplitType.DEV,
    sig: str = "",
) -> ProtocolManifest:
    h = "a" * 64
    return ProtocolManifest(
        protocol_id="p_test",
        assessment_class=assessment_class,
        split=split,
        families=[FamilySpec(family_id="F01", title="Reasoning", scorer_id="s1")],
        arms=[ArmKind.NATIVE_FROZEN],
        budgets=[BudgetProfile(budget_id="text_standard")],
        scorers=[ScorerSpec(scorer_id="s1", version="1.0", code_digest=h, rubric_digest=h)],
        dataset_commitment=DatasetCommitment(
            dataset_id="ds1",
            split=split,
            group_count=1,
            task_count=1,
            content_digest=h,
            oracle_digest=h,
            seed_commitment=h,
            provenance_card_digest=h,
        ),
        claim_scope="internal test",
        expiry_utc="2028-01-01T00:00:00Z",
        custodian_signature=sig,
    )


def test_strict_json_rejects_duplicate_keys_and_non_finite() -> None:
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        strict_json_loads('{"a": 1, "a": 2}')
    with pytest.raises(ValueError, match="Non-finite"):
        strict_json_loads('{"x": NaN}')
    with pytest.raises(ValueError, match="Non-finite"):
        strict_json_loads('{"x": Infinity}')
    with pytest.raises(ValueError, match="Non-finite"):
        canonical_json({"x": float("nan")})


def test_protocol_signature_and_expiry_rules() -> None:
    secret = "custodian-secret-key-0123456789"
    # Unsigned dev manifest is permitted ONLY as engineering_internal.
    assert validate_protocol_manifest(_sample_manifest()) == []

    # Sealed manifest requires custodian signature.
    sealed_unsigned = _sample_manifest(
        assessment_class=AssessmentClass.EXTERNAL_INDEPENDENT, split=SplitType.SEALED
    )
    assert "missing_custodian_signature" in validate_protocol_manifest(sealed_unsigned)

    sig = sign_manifest_hmac(sealed_unsigned, secret)
    sealed_signed = sealed_unsigned.model_copy(update={"custodian_signature": sig})
    assert validate_protocol_manifest(sealed_signed, custodian_secret=secret) == []
    assert "invalid_custodian_signature" in validate_protocol_manifest(
        sealed_signed, custodian_secret="wrong-secret-key-0123456789"
    )

    # Expired manifest fails.
    expired = _sample_manifest().model_copy(update={"expiry_utc": "2020-01-01T00:00:00Z"})
    assert "protocol_expired" in validate_protocol_manifest(
        expired, now_utc=datetime(2026, 12, 20, tzinfo=timezone.utc)
    )


def test_structural_leakage_detector_catches_duplicates_and_metadata() -> None:
    records = [
        {
            "split": "dev",
            "id": "d1",
            "text": "The red sphere sits on the oak shelf today.",
            "structure_hash": "sh1",
            "public": {},
        },
        {
            "split": "sealed",
            "id": "s1",
            "text": "the red sphere sits on the oak shelf today!",
            "structure_hash": "sh2",
            "public": {},
        },
        {
            "split": "sealed",
            "id": "s2",
            "text": "Completely distinct sentence here now.",
            "structure_hash": "sh1",
            "public": {},
        },
        {
            "split": "sealed",
            "id": "s3",
            "text": "Unique item with leaked gold.",
            "structure_hash": "sh3",
            "public": {"expected_answer": "42"},
        },
    ]
    findings = detect_cross_split_leakage(records)
    kinds = {f.kind for f in findings}
    assert "exact_or_normalized_dup" in kinds
    assert "structure_hash_dup" in kinds
    assert "forbidden_metadata:expected_answer" in kinds


def test_attempt_ledger_enforces_one_shot_sealed_and_private_oracle_perms(tmp_path: Path) -> None:
    ledger = AttemptLedger(tmp_path / "attempts.jsonl")
    with pytest.raises(PermissionError, match="dirty_working_tree"):
        ledger.record_attempt(
            protocol_id="p1",
            protocol_digest="a" * 64,
            dataset_digest="b" * 64,
            split=SplitType.SEALED,
            git_sha="1234567",
            git_dirty=True,
            eval_tag="eval-iiec-v1",
            run_id="r1",
        )
    with pytest.raises(PermissionError, match="missing_eval_iiec_tag"):
        ledger.record_attempt(
            protocol_id="p1",
            protocol_digest="a" * 64,
            dataset_digest="b" * 64,
            split=SplitType.SEALED,
            git_sha="1234567",
            git_dirty=False,
            eval_tag="v1.0",
            run_id="r1",
        )
    ledger.record_attempt(
        protocol_id="p1",
        protocol_digest="a" * 64,
        dataset_digest="b" * 64,
        split=SplitType.SEALED,
        git_sha="1234567",
        git_dirty=False,
        eval_tag="eval-iiec-v1",
        run_id="r1",
    )
    with pytest.raises(PermissionError, match="already_consumed"):
        ledger.record_attempt(
            protocol_id="p1",
            protocol_digest="a" * 64,
            dataset_digest="b" * 64,
            split=SplitType.SEALED,
            git_sha="1234567",
            git_dirty=False,
            eval_tag="eval-iiec-v1",
            run_id="r2",
        )

    # Private oracle store created with owner-only permissions.
    oracle_dir = tmp_path / "custodian_private"
    digest = write_private_oracle_store(oracle_dir, {"ep1": {"expected_answer": "42"}})
    assert len(digest) == 64
    assert stat.S_IMODE((oracle_dir / "oracles.json").stat().st_mode) == 0o600
    assert stat.S_IMODE(oracle_dir.stat().st_mode) == 0o700


def test_iiec_004_trusted_capability_atomic_replace_and_revocation(tmp_path: Path) -> None:
    clear_trusted_capabilities()
    try:
        m1 = tmp_path / "m1.json"
        m1.write_text(
            json.dumps(
                [
                    {
                        "capability_id": "cap.one",
                        "version": "1",
                        "input_schema": {"type": "object"},
                    },
                    {
                        "capability_id": "cap.two",
                        "version": "1",
                        "input_schema": {"type": "object"},
                    },
                ]
            ),
            encoding="utf-8",
        )
        assert load_trusted_capabilities_from_file(m1) == 2
        assert resolve_trusted_capability("*", "cap.one", "1") is not None
        assert resolve_trusted_capability("*", "cap.two", "1") is not None

        # Duplicate JSON key rejected without mutating existing snapshot.
        bad_dup_key = tmp_path / "bad_dup.json"
        bad_dup_key.write_text(
            '[{"capability_id":"x","capability_id":"y","version":"1"}]', encoding="utf-8"
        )
        with pytest.raises(ValueError, match="Duplicate JSON key"):
            load_trusted_capabilities_from_file(bad_dup_key)
        assert resolve_trusted_capability("*", "cap.one", "1") is not None

        # Duplicate (scope, id, version) entry rejected atomically.
        bad_dup_entry = tmp_path / "bad_entry.json"
        bad_dup_entry.write_text(
            json.dumps(
                [
                    {
                        "capability_id": "cap.three",
                        "version": "1",
                        "input_schema": {"type": "object"},
                    },
                    {
                        "capability_id": "cap.three",
                        "version": "1",
                        "input_schema": {"type": "object"},
                    },
                ]
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="Duplicate capability definition"):
            load_trusted_capabilities_from_file(bad_dup_entry)
        assert resolve_trusted_capability("*", "cap.three", "1") is None
        assert resolve_trusted_capability("*", "cap.one", "1") is not None

        # Reloading with replace=True revokes removed cap.two!
        m2 = tmp_path / "m2.json"
        m2.write_text(
            json.dumps(
                [{"capability_id": "cap.one", "version": "1", "input_schema": {"type": "object"}}]
            ),
            encoding="utf-8",
        )
        assert load_trusted_capabilities_from_file(m2, replace=True) == 1
        assert resolve_trusted_capability("*", "cap.one", "1") is not None
        assert resolve_trusted_capability("*", "cap.two", "1") is None

        # Explicit revocation.
        assert revoke_trusted_capability("*", "cap.one", "1") is True
        assert resolve_trusted_capability("*", "cap.one", "1") is None
        assert revoke_trusted_capability("*", "cap.one", "1") is False
    finally:
        clear_trusted_capabilities()
