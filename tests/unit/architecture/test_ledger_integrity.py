"""LA-17: Verify benchmark LEDGER.md artifact references exist and match metadata."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
ROW_RE = re.compile(
    r"^\|\s*(\d{8}_\d{6})\s*\|\s*`([0-9a-f]+)`\s*\|[^|]+\|[^|]+\|[^|]+\|[^|]+\|[^|]+\|[^|]+\|\s*`([^`]+\.json)`\s*\|$"
)


def test_la17_all_ledger_report_artifacts_exist_and_match_metadata() -> None:
    ledgers = sorted((ROOT / "reports").glob("*/LEDGER.md"))
    assert len(ledgers) >= 2
    checked = 0
    for ledger in ledgers:
        for line in ledger.read_text(encoding="utf-8").splitlines():
            m = ROW_RE.match(line.strip())
            if not m:
                continue
            ts, sha_prefix, filename = m.groups()
            artifact = ledger.parent / filename
            assert artifact.is_file(), f"Missing artifact referenced in {ledger}: {artifact}"
            data = json.loads(artifact.read_text(encoding="utf-8"))
            if "git_sha" in data:
                assert str(data["git_sha"]).startswith(sha_prefix), (
                    f"{artifact} git_sha={data['git_sha']!r} != prefix {sha_prefix!r}"
                )
            if "timestamp" in data:
                assert str(data["timestamp"]) == ts
            checked += 1
    assert checked >= 35
