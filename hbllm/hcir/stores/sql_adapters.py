"""Sanctioned SQLite connection adapters for HCIR domain modules (ADLI-037).

Keeps direct ``sqlite3`` and ``open_connection`` imports strictly inside
``hbllm/hcir/stores/`` while preserving existing schemas and store-wiring compatibility.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from hbllm.persistence.sqlite_profiles import open_connection

STORE_IO_ERROR: tuple[type[BaseException], ...] = (OSError, sqlite3.Error)


def open_option_dedup_connection(db_path: str | Path) -> Any:
    """Open the durable option-discovery dedup/outbox SQLite ledger connection."""
    return open_connection(db_path, profile="event_log", isolation_level=None)


def open_owner_rule_connection(db_path: str | Path, *, row_factory: bool = False) -> Any:
    """Open the durable owner-policy SQLite store connection."""
    conn = open_connection(db_path)
    if row_factory:
        conn.row_factory = sqlite3.Row
    return conn


__all__ = [
    "STORE_IO_ERROR",
    "open_option_dedup_connection",
    "open_owner_rule_connection",
]
