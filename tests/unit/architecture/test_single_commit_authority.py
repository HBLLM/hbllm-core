"""Ratchet: TransactionManager may only be constructed at kernel authority sites.

Every production commit must flow through a workspace-attached manager
(`workspace.transaction_manager`) or a spawned sibling (`tm.spawn_for(ws)`)
sharing the verification pipeline. Ad-hoc ``TransactionManager(workspace)``
constructions elsewhere would bypass governance.
"""

from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
ALLOWED = {
    "hbllm/hcir/kernel/transaction_manager.py",
    "hbllm/hcir/kernel/services.py",
    "hbllm/hcir/workspace.py",
    "hbllm/runtime/bootstrap.py",
}
PATTERN = re.compile(r"\bTransactionManager\(")


def test_no_adhoc_transaction_manager_construction() -> None:
    offenders: list[str] = []
    for path in (REPO / "hbllm").rglob("*.py"):
        rel = path.relative_to(REPO).as_posix()
        if rel in ALLOWED:
            continue
        for lineno, line in enumerate(path.read_text().splitlines(), start=1):
            code = line.split("#", 1)[0]
            if PATTERN.search(code) and "class TransactionManager(" not in code:
                offenders.append(f"{rel}:{lineno}: {line.strip()}")
    assert not offenders, "ad-hoc TransactionManager constructions:\n" + "\n".join(offenders)
