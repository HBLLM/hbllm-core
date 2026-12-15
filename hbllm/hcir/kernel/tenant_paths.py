"""Canonical tenant learning-ledger path derivation and legacy upgrade guards."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from urllib.parse import quote


def legacy_sanitized_tenant_name(tenant_id: str) -> str:
    """Historic 92ed558 sanitizer: preserves alphanumeric chars (incl. Unicode) plus '-' and '_'."""
    return "".join(ch if (ch.isalnum() or ch in "-_") else "_" for ch in str(tenant_id))


def tenant_learning_scope_dir(base_learning_dir: Path, tenant_id: str) -> Path:
    """Return the collision-free tenant-scoped learning ledger directory."""
    tid_str = str(tenant_id)
    encoded = quote(tid_str, safe="-_.~")
    digest8 = hashlib.sha256(tid_str.encode("utf-8")).hexdigest()[:8]
    return Path(base_learning_dir) / "tenants" / f"{encoded}__{digest8}"


def assert_no_unmigrated_legacy_learning_dir(base_learning_dir: Path, tenant_id: str) -> None:
    """Fail closed at boot if an unmigrated legacy dir, quarantined dir, partial staging, or bad manifest exists."""
    tenants_root = Path(base_learning_dir) / "tenants"
    if not tenants_root.exists():
        return
    scope_dir = tenant_learning_scope_dir(base_learning_dir, tenant_id)
    staging_dir = tenants_root / f".staging_{scope_dir.name}"
    if staging_dir.exists():
        raise RuntimeError(
            f"Incomplete tenant learning migration staging '{staging_dir}' detected for '{tenant_id}'; "
            "complete or roll back offline migration before boot."
        )
    legacy_name = legacy_sanitized_tenant_name(tenant_id)
    legacy_dir = tenants_root / legacy_name
    quarantine_dir = tenants_root / "_quarantine" / legacy_name
    if quarantine_dir.exists():
        raise RuntimeError(
            f"Quarantined ambiguous legacy tenant directory '{quarantine_dir}' affects '{tenant_id}'; "
            "operator resolution required before boot."
        )
    if legacy_dir != scope_dir and legacy_dir.is_dir():
        has_db = any(
            (legacy_dir / fname).exists()
            for fname in ("option_dedup.db", "library_learner_inbox.db")
        )
        if has_db:
            raise RuntimeError(
                f"Unmigrated legacy tenant learning directory '{legacy_dir}' detected for '{tenant_id}'; "
                "run offline tenant-authoritative migration before boot."
            )
    manifest_path = scope_dir / ".migration_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("tenant_id") != str(tenant_id) or manifest.get("status") != "active":
            raise RuntimeError(
                f"Invalid migration manifest '{manifest_path}' for tenant '{tenant_id}'; refusing boot."
            )
