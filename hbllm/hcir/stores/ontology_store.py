"""Indexed SQLite Open-Vocabulary Lexical & Ontology Store for HCIR (Track T1).

Stores 100K+ grounded lemmas, POS tags, definitions, thematic verb frames,
synonyms, and hypernym links on disk with O(1) indexed lookup (< 0.1ms) and
zero working-graph RAM bloat, keeping ``TieredWorkspace`` within its active
node budget while giving ``hcir/language`` full open-vocabulary coverage.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import threading
import time
from collections import deque
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_ONTOLOGY_DB = (
    Path(__file__).resolve().parents[3] / "checkpoints" / "t1_ontology" / "lexical_ontology.db"
)
_CORPUS_FREQ_RE = re.compile(r"\(freq=(\d+)\)")


@dataclass(frozen=True)
class StoredLexicalEntry:
    """A lexical/ontological entry fetched from ``LexicalOntologyStore``."""

    lemma: str
    pos: str
    language: str
    definition: str = ""
    hypernyms: tuple[str, ...] = ()
    synonyms: tuple[str, ...] = ()
    thematic_roles: tuple[str, ...] = ()
    domain: str = "general"
    source: str = ""
    frequency: int = 0


@dataclass(frozen=True)
class StoredLexicalSense:
    """Sense-first ontological record independent of surface lemma collision."""

    sense_id: str
    synset_id: str
    language: str
    lemma: str
    pos: str
    definition: str = ""
    domain: str = "general"
    hypernyms: tuple[str, ...] = ()
    thematic_frames: tuple[str, ...] = ()
    confidence: float = 0.85
    status: str = "active"
    provenance: str = ""
    revision: int = 1
    updated_at: float = 0.0


@dataclass(frozen=True)
class ConceptAlignmentCandidate:
    """Bilingual alignment candidate with context confidence and provenance."""

    language: str
    lemma: str
    en_concept: str
    confidence: float
    source: str = ""


def compute_ontology_sense_id(language: str, pos: str, synset_or_def_key: str) -> str:
    """Compute a deterministic sense ID decoupled from surface lemma overwrites."""
    digest = hashlib.blake2b(
        f"{language.lower()}|{pos.lower()}|{synset_or_def_key}".encode(), digest_size=10
    ).hexdigest()
    return f"sense_{language.lower()}_{pos.lower()}_{digest}"


class LexicalOntologyStore:
    """Fast, read-mostly SQLite store for 100K+ open-vocabulary lexical entries."""

    def __init__(self, db_path: Path | str = DEFAULT_ONTOLOGY_DB) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        # R19: isolation_level=None enables explicit BEGIN IMMEDIATE serialized by _write_lock.
        self._write_lock = threading.RLock()
        self._tx_depth: int = 0
        self._conn = sqlite3.connect(
            str(self.db_path),
            check_same_thread=False,
            isolation_level=None,
        )
        self._conn.execute("PRAGMA busy_timeout=5000;")
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute("PRAGMA cache_size=-32768;")
        self._conn.execute("PRAGMA temp_store=MEMORY;")
        self._conn.execute("PRAGMA mmap_size=268435456;")
        self._trusted_cache: dict[tuple[str, str], bool] = {}
        self._freq_cache: dict[tuple[str, str], int] = {}
        self._lookup_cache: dict[tuple[str, str], list[StoredLexicalEntry]] = {}
        self._hypernyms_cache: dict[tuple[str, str], list[str]] = {}
        self._is_a_cache: dict[tuple[str, str, str, int, int], bool] = {}
        self._relations_cache: dict[tuple[str, str, str], list[tuple[str, str, float]]] = {}
        self._antonym_cache: dict[tuple[str, str, str], bool] = {}
        self._align_cache: dict[tuple[str, str], str | None] = {}
        self._surface_cache: dict[tuple[str, str], list[tuple[str, str]]] = {}
        self._translit_cache: dict[tuple[str, str], list[str]] = {}
        self._revision: int = 0
        self._init_schema()

    @contextmanager
    def _write_tx(self) -> Iterator[None]:
        """Serialize single-process writers with RLock + explicit BEGIN IMMEDIATE (R19)."""
        with self._write_lock:
            outer = self._tx_depth == 0
            if outer:
                self._conn.execute("BEGIN IMMEDIATE;")
            self._tx_depth += 1
            try:
                yield
            except BaseException:
                self._tx_depth -= 1
                if outer and self._conn.in_transaction:
                    self._conn.execute("ROLLBACK;")
                raise
            else:
                self._tx_depth -= 1
                if outer and self._conn.in_transaction:
                    self._conn.execute("COMMIT;")

    @property
    def revision(self) -> int:
        """Monotonic store mutation counter for downstream vocabulary/index caches."""
        return self._revision

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS lexical_entries (
                language TEXT NOT NULL,
                lemma TEXT NOT NULL,
                pos TEXT NOT NULL,
                definition TEXT NOT NULL DEFAULT '',
                hypernyms_json TEXT NOT NULL DEFAULT '[]',
                synonyms_json TEXT NOT NULL DEFAULT '[]',
                thematic_roles_json TEXT NOT NULL DEFAULT '[]',
                domain TEXT NOT NULL DEFAULT 'general',
                source TEXT NOT NULL DEFAULT '',
                frequency INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (language, lemma, pos)
            );
            CREATE INDEX IF NOT EXISTS idx_lex_lang_lemma
                ON lexical_entries (language, lemma);
            CREATE TABLE IF NOT EXISTS hypernym_edges (
                language TEXT NOT NULL,
                child TEXT NOT NULL,
                parent TEXT NOT NULL,
                source TEXT NOT NULL DEFAULT '',
                PRIMARY KEY (language, child, parent)
            );
            CREATE INDEX IF NOT EXISTS idx_hyp_lang_child
                ON hypernym_edges (language, child);
            CREATE TABLE IF NOT EXISTS semantic_relations (
                language TEXT NOT NULL,
                subject TEXT NOT NULL,
                relation TEXT NOT NULL,
                object TEXT NOT NULL,
                weight REAL NOT NULL DEFAULT 1.0,
                source TEXT NOT NULL DEFAULT '',
                PRIMARY KEY (language, subject, relation, object)
            );
            CREATE INDEX IF NOT EXISTS idx_semrel_lang_subj_rel
                ON semantic_relations (language, subject, relation);
            CREATE INDEX IF NOT EXISTS idx_semrel_lang_obj_rel
                ON semantic_relations (language, object, relation);
            CREATE TABLE IF NOT EXISTS concept_alignments (
                language TEXT NOT NULL,
                lemma TEXT NOT NULL,
                en_concept TEXT NOT NULL,
                confidence REAL NOT NULL DEFAULT 1.0,
                source TEXT NOT NULL DEFAULT '',
                PRIMARY KEY (language, lemma, en_concept)
            );
            CREATE INDEX IF NOT EXISTS idx_align_lang_lemma
                ON concept_alignments (language, lemma);
            CREATE INDEX IF NOT EXISTS idx_align_lang_en
                ON concept_alignments (language, en_concept);
            CREATE TABLE IF NOT EXISTS surface_forms (
                language TEXT NOT NULL,
                surface TEXT NOT NULL,
                lemma TEXT NOT NULL,
                pos TEXT NOT NULL DEFAULT '',
                tags_json TEXT NOT NULL DEFAULT '[]',
                PRIMARY KEY (language, surface, lemma, pos)
            );
            CREATE INDEX IF NOT EXISTS idx_surface_lang_form
                ON surface_forms (language, surface);
            CREATE TABLE IF NOT EXISTS transliterations (
                language TEXT NOT NULL,
                romanized TEXT NOT NULL,
                native TEXT NOT NULL,
                count INTEGER NOT NULL DEFAULT 1,
                source TEXT NOT NULL DEFAULT '',
                PRIMARY KEY (language, romanized, native)
            );
            CREATE INDEX IF NOT EXISTS idx_translit_lang_rom
                ON transliterations (language, romanized);
            CREATE TABLE IF NOT EXISTS lexical_senses (
                sense_id TEXT PRIMARY KEY,
                synset_id TEXT NOT NULL,
                language TEXT NOT NULL,
                lemma TEXT NOT NULL,
                pos TEXT NOT NULL,
                definition TEXT NOT NULL DEFAULT '',
                domain TEXT NOT NULL DEFAULT 'general',
                hypernyms_json TEXT NOT NULL DEFAULT '[]',
                thematic_frames_json TEXT NOT NULL DEFAULT '[]',
                confidence REAL NOT NULL DEFAULT 0.85,
                status TEXT NOT NULL DEFAULT 'active',
                provenance TEXT NOT NULL DEFAULT '',
                revision INTEGER NOT NULL DEFAULT 1,
                updated_at REAL NOT NULL DEFAULT 0.0
            );
            CREATE INDEX IF NOT EXISTS idx_sense_lang_lemma
                ON lexical_senses (language, lemma, status);
            CREATE INDEX IF NOT EXISTS idx_sense_synset
                ON lexical_senses (synset_id);
            CREATE TABLE IF NOT EXISTS ontology_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS ontology_source_support (
                table_name TEXT NOT NULL,
                key_id TEXT NOT NULL,
                source TEXT NOT NULL,
                weight REAL NOT NULL,
                version INTEGER NOT NULL DEFAULT 0,
                revoked INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (table_name, key_id, source)
            );
            """
        )
        with self._write_lock:
            with self._write_tx():
                cols = {
                    row[1]
                    for row in self._conn.execute("PRAGMA table_info(lexical_entries);").fetchall()
                }
                if "frequency" not in cols:
                    self._conn.execute(
                        "ALTER TABLE lexical_entries ADD COLUMN frequency INTEGER NOT NULL DEFAULT 0;"
                    )
                sup_cols = {
                    row[1]
                    for row in self._conn.execute(
                        "PRAGMA table_info(ontology_source_support);"
                    ).fetchall()
                }
                if "version" not in sup_cols:
                    self._conn.execute(
                        "ALTER TABLE ontology_source_support ADD COLUMN version INTEGER NOT NULL DEFAULT 0;"
                    )
                if "revoked" not in sup_cols:
                    self._conn.execute(
                        "ALTER TABLE ontology_source_support ADD COLUMN revoked INTEGER NOT NULL DEFAULT 0;"
                    )
                # Idempotent migration: backfill legacy semantic_relations & concept_alignments
                # rows into ontology_source_support so new lower-confidence sources never clobber
                # pre-existing independent support (R20B).
                self._migrate_legacy_source_support_in_tx()
                # Hydrate durable monotonic revision across reopen/restart (R20 / AGKI-012).
                rev_row = self._conn.execute(
                    "SELECT value FROM ontology_meta WHERE key = 'revision';"
                ).fetchone()
                if rev_row is not None:
                    try:
                        self._revision = max(0, int(rev_row[0]))
                    except (TypeError, ValueError):
                        self._revision = 0

        cur = self._conn.execute("SELECT count(*) FROM lexical_entries;")
        row = cur.fetchone()
        if row and row[0] == 0:
            from hbllm.hcir.language.ontology_bootstrap import CORE_ONTOLOGY_RECORDS

            self.upsert_many(CORE_ONTOLOGY_RECORDS, source="core_bootstrap")

    def _migrate_legacy_source_support_in_tx(self) -> int:
        """Idempotently backfill legacy projection rows lacking source-support records (R20B)."""
        migrated = 0
        rel_rows = self._conn.execute(
            "SELECT language, subject, relation, object, weight, source FROM semantic_relations"
        ).fetchall()
        for lang, subj, rel, obj, wt, src in rel_rows:
            key_id = f"{lang}\0{subj}\0{rel}\0{obj}"
            exists = self._conn.execute(
                "SELECT 1 FROM ontology_source_support "
                "WHERE table_name = 'semantic_relations' AND key_id = ? LIMIT 1",
                (key_id,),
            ).fetchone()
            if exists is None and math.isfinite(float(wt)) and float(wt) > 0.0:
                eff_src = str(src or "").strip() or "legacy_uncalibrated"
                self._conn.execute(
                    "INSERT OR IGNORE INTO ontology_source_support "
                    "(table_name, key_id, source, weight) VALUES ('semantic_relations', ?, ?, ?)",
                    (key_id, eff_src, float(wt)),
                )
                migrated += 1
        align_rows = self._conn.execute(
            "SELECT language, lemma, en_concept, confidence, source FROM concept_alignments"
        ).fetchall()
        for lang, lem, en_c, conf, src in align_rows:
            key_id = f"{lang}\0{lem}\0{en_c}"
            exists = self._conn.execute(
                "SELECT 1 FROM ontology_source_support "
                "WHERE table_name = 'concept_alignments' AND key_id = ? LIMIT 1",
                (key_id,),
            ).fetchone()
            if exists is None and math.isfinite(float(conf)) and float(conf) > 0.0:
                eff_src = str(src or "").strip() or "legacy_uncalibrated"
                self._conn.execute(
                    "INSERT OR IGNORE INTO ontology_source_support "
                    "(table_name, key_id, source, weight) VALUES ('concept_alignments', ?, ?, ?)",
                    (key_id, eff_src, max(0.0, min(1.0, float(conf)))),
                )
                migrated += 1

        return migrated

    def _stage_revision_in_tx(self) -> int:
        """Persist monotonic revision increment inside open SQLite tx WITHOUT mutating RAM yet (R20B)."""
        cur_row = self._conn.execute(
            "SELECT value FROM ontology_meta WHERE key = 'revision';"
        ).fetchone()
        db_rev = self._revision
        if cur_row is not None:
            try:
                db_rev = max(db_rev, int(cur_row[0]))
            except (TypeError, ValueError):
                pass
        next_rev = db_rev + 1
        self._conn.execute(
            "INSERT INTO ontology_meta (key, value) VALUES ('revision', ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value;",
            (str(next_rev),),
        )
        return next_rev

    def _commit_revision_in_ram(self, staged_rev: int | None) -> None:
        """Publish staged revision to RAM ONLY after SQLite transaction commits cleanly (R20B)."""
        if staged_rev is not None and staged_rev > self._revision:
            self._revision = staged_rev

    def upsert_many(
        self,
        records: Iterable[Any],
        *,
        source: str = "",
        preserve_existing: bool = False,
        snapshot_out: dict[str, Any] | None = None,
    ) -> tuple[int, int]:
        """Bulk-upsert lexical records and hypernym edges in one SQLite transaction."""
        records_list = list(records)
        entry_rows: list[tuple[str, str, str, str, str, str, str, str, str, int]] = []
        edge_rows: list[tuple[str, str, str, str]] = []

        for rec in records_list:
            lemma = str(rec.lemma).strip().lower()
            if not lemma:
                continue
            lang = str(rec.language).strip().lower() or "en"
            pos = str(rec.pos).strip().lower() or "noun"
            # R19: Strip self-edges consistently from BOTH hypernyms_json AND edge_rows!
            hyps = [
                str(h).strip().lower()
                for h in rec.hypernyms
                if str(h).strip() and str(h).strip().lower() != lemma
            ]
            syns = [str(s).strip().lower() for s in rec.synonyms if str(s).strip()]
            roles = [str(r).strip() for r in rec.thematic_roles if str(r).strip()]
            defn = str(rec.definition or "")
            freq = int(getattr(rec, "frequency", 0) or 0)
            if freq == 0 and defn:
                m_freq = _CORPUS_FREQ_RE.search(defn)
                if m_freq:
                    freq = int(m_freq.group(1))
            entry_rows.append(
                (
                    lang,
                    lemma,
                    pos,
                    defn,
                    json.dumps(hyps, ensure_ascii=False),
                    json.dumps(syns, ensure_ascii=False),
                    json.dumps(roles, ensure_ascii=False),
                    str(rec.domain or "general"),
                    source,
                    freq,
                )
            )
            for parent in hyps:
                edge_rows.append((lang, lemma, parent, source))

        on_conflict_sql = (
            """
            ON CONFLICT(language, lemma, pos) DO UPDATE SET
                definition = CASE WHEN lexical_entries.definition != '' THEN lexical_entries.definition ELSE excluded.definition END,
                hypernyms_json = CASE WHEN lexical_entries.hypernyms_json != '[]' THEN lexical_entries.hypernyms_json ELSE excluded.hypernyms_json END,
                synonyms_json = CASE WHEN lexical_entries.synonyms_json != '[]' THEN lexical_entries.synonyms_json ELSE excluded.synonyms_json END,
                thematic_roles_json = CASE WHEN lexical_entries.thematic_roles_json != '[]' THEN lexical_entries.thematic_roles_json ELSE excluded.thematic_roles_json END,
                domain = CASE WHEN lexical_entries.source IN ('core_ontology', 'core_bootstrap', 't3_llm_scaffold', 't4_reading_curriculum', 'wordnet') THEN lexical_entries.domain ELSE excluded.domain END,
                source = CASE WHEN lexical_entries.source IN ('core_ontology', 'core_bootstrap', 't3_llm_scaffold', 't4_reading_curriculum', 'wordnet') OR lexical_entries.definition != '' THEN lexical_entries.source ELSE excluded.source END,
                frequency = MAX(lexical_entries.frequency, excluded.frequency)
            """
            if preserve_existing
            else """
            ON CONFLICT(language, lemma, pos) DO UPDATE SET
                definition = CASE WHEN excluded.definition != '' THEN excluded.definition ELSE lexical_entries.definition END,
                hypernyms_json = CASE WHEN excluded.hypernyms_json != '[]' THEN excluded.hypernyms_json ELSE lexical_entries.hypernyms_json END,
                synonyms_json = CASE WHEN excluded.synonyms_json != '[]' THEN excluded.synonyms_json ELSE lexical_entries.synonyms_json END,
                thematic_roles_json = CASE WHEN excluded.thematic_roles_json != '[]' THEN excluded.thematic_roles_json ELSE lexical_entries.thematic_roles_json END,
                domain = excluded.domain,
                source = excluded.source,
                frequency = MAX(lexical_entries.frequency, excluded.frequency)
            """
        )

        with self._write_lock:
            staged_rev: int | None = None
            with self._write_tx():
                # R19: Validate batch cycles INSIDE the same write transaction as publication!
                if edge_rows and not self._validate_hypernym_batch(edge_rows):
                    return 0, 0
                before_snaps = (
                    self.snapshot_records(records_list) if snapshot_out is not None else None
                )
                self._conn.executemany(
                    f"""
                    INSERT INTO lexical_entries (
                        language, lemma, pos, definition,
                        hypernyms_json, synonyms_json, thematic_roles_json, domain, source, frequency
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    {on_conflict_sql}
                    """,
                    entry_rows,
                )
                if edge_rows:
                    self._conn.executemany(
                        """
                        INSERT OR IGNORE INTO hypernym_edges (language, child, parent, source)
                        VALUES (?, ?, ?, ?)
                        """,
                        edge_rows,
                    )
                if snapshot_out is not None and before_snaps is not None:
                    after_snaps = self.snapshot_records(records_list)
                    after_entries = {tuple(x["key"]): x["before"] for x in after_snaps["entries"]}
                    after_edges = {tuple(x["key"]): x["before"] for x in after_snaps["edges"]}
                    snapshot_out.clear()
                    snapshot_out["entries"] = [
                        {
                            "key": x["key"],
                            "before": x["before"],
                            "after": after_entries.get(tuple(x["key"])),
                        }
                        for x in before_snaps["entries"]
                    ]
                    snapshot_out["edges"] = [
                        {
                            "key": x["key"],
                            "before": x["before"],
                            "after": after_edges.get(tuple(x["key"])),
                        }
                        for x in before_snaps["edges"]
                    ]
                staged_rev = self._stage_revision_in_tx()
            self._commit_revision_in_ram(staged_rev)
            self._clear_all_caches()
        return len(entry_rows), len(edge_rows)

    def _clear_all_caches(self) -> None:
        self._trusted_cache.clear()
        self._freq_cache.clear()
        self._lookup_cache.clear()
        self._hypernyms_cache.clear()
        self._is_a_cache.clear()
        self._relations_cache.clear()
        self._antonym_cache.clear()
        self._align_cache.clear()
        self._surface_cache.clear()
        self._translit_cache.clear()

    def snapshot_records(self, records: Iterable[Any]) -> dict[str, Any]:
        """Capture exact SQLite before-images for only the lexical entries & edges in *records*."""
        entry_snaps: list[dict[str, Any]] = []
        edge_snaps: list[dict[str, Any]] = []
        seen_entries: set[tuple[str, str, str]] = set()
        seen_edges: set[tuple[str, str, str]] = set()
        cur = self._conn.cursor()
        for rec in records:
            lemma = str(getattr(rec, "lemma", "")).strip().lower()
            if not lemma:
                continue
            lang = str(getattr(rec, "language", "en")).strip().lower() or "en"
            pos = str(getattr(rec, "pos", "noun")).strip().lower() or "noun"
            ek = (lang, lemma, pos)
            if ek not in seen_entries:
                seen_entries.add(ek)
                row = cur.execute(
                    """
                    SELECT language, lemma, pos, definition, hypernyms_json, synonyms_json,
                           thematic_roles_json, domain, source, frequency
                    FROM lexical_entries WHERE language = ? AND lemma = ? AND pos = ?
                    """,
                    ek,
                ).fetchone()
                entry_snaps.append(
                    {"key": list(ek), "before": list(row) if row is not None else None}
                )
            for h in getattr(rec, "hypernyms", ()) or ():
                parent = str(h).strip().lower()
                if not parent or parent == lemma:
                    continue
                hk = (lang, lemma, parent)
                if hk not in seen_edges:
                    seen_edges.add(hk)
                    hrow = cur.execute(
                        """
                        SELECT language, child, parent, source
                        FROM hypernym_edges WHERE language = ? AND child = ? AND parent = ?
                        """,
                        hk,
                    ).fetchone()
                    edge_snaps.append(
                        {"key": list(hk), "before": list(hrow) if hrow is not None else None}
                    )
        return {"entries": entry_snaps, "edges": edge_snaps}

    def compensate_records(
        self, snapshots: dict[str, Any], *, expected_source: str
    ) -> tuple[int, list[dict[str, Any]]]:
        """CAS-safe compensation of scoped ontology-store rows touched by a rolled-back saga."""
        reverted = 0
        conflicts: list[dict[str, Any]] = []
        with self._write_lock:
            with self._write_tx():
                for item in snapshots.get("edges", []):
                    lang, child, parent = item["key"]
                    before = item.get("before")
                    after = item.get("after")
                    cur_row = self._conn.execute(
                        "SELECT language, child, parent, source FROM hypernym_edges WHERE language = ? AND child = ? AND parent = ?",
                        (lang, child, parent),
                    ).fetchone()
                    if before is None:
                        if cur_row is None:
                            continue
                        if after is not None:
                            if list(cur_row) != list(after):
                                conflicts.append(
                                    {
                                        "item_kind": "ontology_edge",
                                        "item_id": f"{lang}:{child}->{parent}",
                                        "reason": "cas_conflict:concurrent_ontology_edge_write",
                                    }
                                )
                                continue
                        elif str(cur_row[3]) != expected_source:
                            conflicts.append(
                                {
                                    "item_kind": "ontology_edge",
                                    "item_id": f"{lang}:{child}->{parent}",
                                    "reason": "cas_conflict:concurrent_ontology_edge_write",
                                }
                            )
                            continue
                        res_del = self._conn.execute(
                            "DELETE FROM hypernym_edges WHERE language = ? AND child = ? AND parent = ? AND source = ?",
                            (lang, child, parent, str(cur_row[3])),
                        )
                        if res_del.rowcount:
                            reverted += 1
                for item in snapshots.get("entries", []):
                    lang, lemma, pos = item["key"]
                    before = item.get("before")
                    after = item.get("after")
                    cur_row = self._conn.execute(
                        """
                        SELECT language, lemma, pos, definition, hypernyms_json, synonyms_json,
                               thematic_roles_json, domain, source, frequency
                        FROM lexical_entries WHERE language = ? AND lemma = ? AND pos = ?
                        """,
                        (lang, lemma, pos),
                    ).fetchone()
                    if before is None:
                        if cur_row is None:
                            continue
                        if after is not None:
                            if list(cur_row) != list(after):
                                conflicts.append(
                                    {
                                        "item_kind": "ontology_entry",
                                        "item_id": f"{lang}:{lemma}:{pos}",
                                        "reason": "cas_conflict:concurrent_ontology_entry_write",
                                    }
                                )
                                continue
                        elif str(cur_row[8]) != expected_source:
                            conflicts.append(
                                {
                                    "item_kind": "ontology_entry",
                                    "item_id": f"{lang}:{lemma}:{pos}",
                                    "reason": "cas_conflict:concurrent_ontology_entry_write",
                                }
                            )
                            continue
                        res_del = self._conn.execute(
                            """
                            DELETE FROM lexical_entries
                            WHERE language = ? AND lemma = ? AND pos = ?
                              AND definition = ? AND hypernyms_json = ? AND synonyms_json = ?
                              AND thematic_roles_json = ? AND domain = ? AND source = ? AND frequency = ?
                            """,
                            tuple(cur_row),
                        )
                        if res_del.rowcount:
                            reverted += 1
                    else:
                        if cur_row is None:
                            conflicts.append(
                                {
                                    "item_kind": "ontology_entry",
                                    "item_id": f"{lang}:{lemma}:{pos}",
                                    "reason": "cas_conflict:concurrent_ontology_entry_delete",
                                }
                            )
                            continue
                        if list(cur_row) == list(before):
                            continue
                        if after is not None:
                            if list(cur_row) != list(after):
                                conflicts.append(
                                    {
                                        "item_kind": "ontology_entry",
                                        "item_id": f"{lang}:{lemma}:{pos}",
                                        "reason": "cas_conflict:concurrent_ontology_entry_update",
                                    }
                                )
                                continue
                        elif str(cur_row[8]) not in (expected_source, str(before[8])):
                            conflicts.append(
                                {
                                    "item_kind": "ontology_entry",
                                    "item_id": f"{lang}:{lemma}:{pos}",
                                    "reason": "cas_conflict:concurrent_ontology_entry_update",
                                }
                            )
                            continue
                        self._conn.execute(
                            """
                            UPDATE lexical_entries
                            SET definition = ?, hypernyms_json = ?, synonyms_json = ?,
                                thematic_roles_json = ?, domain = ?, source = ?, frequency = ?
                            WHERE language = ? AND lemma = ? AND pos = ?
                            """,
                            (
                                before[3],
                                before[4],
                                before[5],
                                before[6],
                                before[7],
                                before[8],
                                int(before[9]),
                                lang,
                                lemma,
                                pos,
                            ),
                        )
                        reverted += 1
                staged_rev = self._stage_revision_in_tx() if reverted else None
            if reverted:
                self._commit_revision_in_ram(staged_rev)
                self._clear_all_caches()
        return reverted, conflicts

    def lookup(self, lemma: str, *, language: str = "en") -> list[StoredLexicalEntry]:
        """O(1) indexed lookup for *lemma* in *language*."""
        key = lemma.strip().lower()
        if not key:
            return []
        cache_key = (language, key)
        with self._write_lock:
            if cache_key in self._lookup_cache:
                return self._lookup_cache[cache_key]
            cur = self._conn.execute(
                """
                SELECT lemma, pos, language, definition,
                       hypernyms_json, synonyms_json, thematic_roles_json, domain, source, frequency
                FROM lexical_entries
                WHERE language = ? AND lemma = ?
                ORDER BY
                    CASE
                        WHEN source = 'core_ontology' THEN 0
                        WHEN source IN ('open_english_wordnet', 't4_reading_curriculum', 't3_llm_scaffold') THEN 1
                        WHEN definition LIKE 'Corpus-grounded%' OR source = 'corpus:gutenberg_cache' THEN 3
                        ELSE 2
                    END,
                    CASE pos
                        WHEN 'noun' THEN 0
                        WHEN 'n' THEN 0
                        WHEN 'verb' THEN 1
                        WHEN 'v' THEN 1
                        WHEN 'adj' THEN 2
                        WHEN 'a' THEN 2
                        WHEN 's' THEN 2
                        ELSE 3
                    END
                """,
                (language, key),
            )
            results: list[StoredLexicalEntry] = []
            for row in cur.fetchall():
                results.append(
                    StoredLexicalEntry(
                        lemma=row[0],
                        pos=row[1],
                        language=row[2],
                        definition=row[3],
                        hypernyms=tuple(json.loads(row[4])),
                        synonyms=tuple(json.loads(row[5])),
                        thematic_roles=tuple(json.loads(row[6])),
                        domain=row[7],
                        source=row[8],
                        frequency=int(row[9] or 0),
                    )
                )
            if len(self._lookup_cache) < 32768:
                self._lookup_cache[cache_key] = results
            return results

    def has_word(self, lemma: str, *, language: str = "en") -> bool:
        key = lemma.strip().lower()
        if not key:
            return False
        cache_key = (language, key)
        with self._write_lock:
            if cache_key in self._lookup_cache:
                return bool(self._lookup_cache[cache_key])
            cur = self._conn.execute(
                "SELECT 1 FROM lexical_entries WHERE language = ? AND lemma = ? LIMIT 1",
                (language, key),
            )
            return cur.fetchone() is not None

    def get_word_frequency(self, lemma: str, *, language: str = "en") -> int:
        """Return max recorded corpus frequency for *lemma* (0 if unknown)."""
        key = lemma.strip().lower()
        if not key:
            return 0
        cache_key = (language, key)
        with self._write_lock:
            if cache_key in self._freq_cache:
                return self._freq_cache[cache_key]
            row = self._conn.execute(
                "SELECT COALESCE(MAX(frequency), 0), definition FROM lexical_entries "
                "WHERE language = ? AND lemma = ?",
                (language, key),
            ).fetchone()
            freq = int(row[0] or 0) if row else 0
            if freq == 0 and row and row[1]:
                m = _CORPUS_FREQ_RE.search(str(row[1]))
                if m:
                    freq = int(m.group(1))
            if len(self._freq_cache) < 16384:
                self._freq_cache[cache_key] = freq
            return freq

    def record_frequencies(self, counts: Mapping[str, int], *, language: str = "en") -> None:
        """Persist or increment word frequencies for existing entries in SQLite."""
        rows = [
            (int(freq), language, str(word).strip().lower())
            for word, freq in counts.items()
            if word and int(freq) > 0
        ]
        if not rows:
            return
        with self._write_lock:
            staged_rev: int | None = None
            with self._write_tx():
                before = self._conn.total_changes
                self._conn.executemany(
                    "UPDATE lexical_entries SET frequency = MAX(frequency, ?) "
                    "WHERE language = ? AND lemma = ? AND frequency < ?",
                    [(f, lang, lem, f) for f, lang, lem in rows],
                )
                if self._conn.total_changes > before:
                    staged_rev = self._stage_revision_in_tx()
            if staged_rev is not None:
                self._commit_revision_in_ram(staged_rev)
                self._freq_cache.clear()
                self._trusted_cache.clear()

    def is_trusted_word(
        self,
        lemma: str,
        *,
        language: str = "en",
        min_corpus_freq: int = 5,
    ) -> bool:
        """Return True if *lemma* is curated/WordNet/curriculum OR meets corpus frequency threshold."""
        key = lemma.strip().lower()
        if not key:
            return False
        cache_key = (language, key)
        with self._write_lock:
            if cache_key in self._trusted_cache:
                return self._trusted_cache[cache_key]
            cur = self._conn.execute(
                "SELECT 1 FROM lexical_entries WHERE language = ? AND lemma = ? "
                "AND (source NOT IN ('corpus:gutenberg_cache', 'hcir_language_gateway', 'discourse_expository') OR frequency >= ?) "
                "LIMIT 1",
                (language, key, int(min_corpus_freq)),
            )
            trusted = cur.fetchone() is not None
            if len(self._trusted_cache) < 8192:
                self._trusted_cache[cache_key] = trusted
            return trusted

    def fuzzy_lookup(
        self,
        word: str,
        *,
        language: str = "en",
        limit: int = 5,
        include_replacements: bool = False,
    ) -> list[str]:
        """Fast O(edits) indexed 1-edit fuzzy lookup against trusted lexical entries.

        Uses B-tree point lookups (``lemma IN (...)``) rather than range scans.
        Defaults to high-precision Phase A edits (transpositions, deletions, missing
        vowels / trailing endings) for sub-5ms lookup and minimal false positives.
        """
        key = word.strip().lower()
        if len(key) < 4 or not key.isalpha():
            return []

        def _query_candidates(cands: list[str]) -> list[tuple[str, str]]:
            hits: list[tuple[str, str]] = []
            for start in range(0, len(cands), 850):
                batch = cands[start : start + 850]
                placeholders = ",".join("?" for _ in batch)
                rows = self._conn.execute(
                    f"SELECT DISTINCT lemma, source FROM lexical_entries "  # nosec B608
                    f"WHERE language = ? AND lemma IN ({placeholders}) "
                    f"AND source != 'corpus:gutenberg_cache'",
                    (language, *batch),
                ).fetchall()
                hits.extend((str(r[0]), str(r[1])) for r in rows)
            return hits

        splits = [(key[:i], key[i:]) for i in range(len(key) + 1)]
        transposes = [
            left + right[1] + right[0] + right[2:] for left, right in splits if len(right) > 1
        ]
        deletes = [
            left + right[1:] for left, right in splits if right and len(left + right[1:]) >= 3
        ]
        fast_inserts = [key + c for c in "esydnl"] + [
            left + c + right for left, right in splits for c in "aeiou"
        ]
        phase_a = sorted(
            {c for c in (*transposes, *deletes, *fast_inserts) if c != key and len(c) >= 3}
        )
        raw_hits = _query_candidates(phase_a) if phase_a else []

        if not raw_hits and include_replacements:
            alphabet = "abcdefghijklmnopqrstuvwxyz"
            replaces = [left + c + right[1:] for left, right in splits if right for c in alphabet]
            seen_a = set(phase_a)
            phase_b = sorted({c for c in replaces if c != key and len(c) >= 3 and c not in seen_a})
            if phase_b:
                raw_hits = _query_candidates(phase_b)

        if not raw_hits:
            return []

        key_sorted = sorted(key)
        trusted_sources = {"core_ontology", "t3_llm_scaffold", "t4_reading_curriculum"}
        # Deduplicate keeping best source per lemma
        best_source: dict[str, str] = {}
        for lemma, src in raw_hits:
            if lemma not in best_source or src in trusted_sources:
                best_source[lemma] = src

        ranked = sorted(
            best_source.items(),
            key=lambda item: (
                0 if sorted(item[0]) == key_sorted else 1,
                0 if item[0][0] == key[0] else 1,
                0 if item[1] in trusted_sources else 1,
                abs(len(item[0]) - len(key)),
                item[0],
            ),
        )
        return [lemma for lemma, _ in ranked[:limit]]

    def get_hypernyms(self, lemma: str, *, language: str = "en") -> list[str]:
        key = lemma.strip().lower()
        if not key:
            return []
        cache_key = (language, key)
        with self._write_lock:
            if cache_key in self._hypernyms_cache:
                return self._hypernyms_cache[cache_key]
            cur = self._conn.execute(
                "SELECT parent FROM hypernym_edges WHERE language = ? AND child = ?",
                (language, key),
            )
            res = [row[0] for row in cur.fetchall()]
            if len(self._hypernyms_cache) < 32768:
                self._hypernyms_cache[cache_key] = res
            return res

    def is_a_detailed(
        self,
        child: str,
        ancestor: str,
        *,
        language: str = "en",
        max_depth: int = 8,
        max_visited: int = 10_000,
        max_edges: int = 50_000,
        deadline_mono: float | None = None,
    ) -> dict[str, Any]:
        """Transitive taxonomic proof distinguishing ``true``, ``false``, and ``truncated`` (R19/AGKI-009)."""
        start = child.strip().lower()
        target = ancestor.strip().lower()
        with self._write_lock:
            if not start or not target:
                return {"status": "false", "path": [], "revision": self._revision}
            if start == target:
                return {"status": "true", "path": [start], "revision": self._revision}
            eff_depth = max(0, int(max_depth))
            visited: set[str] = {start}
            queue: deque[tuple[str, list[str], int]] = deque([(start, [start], 0)])
            truncated = False
            edges_examined = 0
            while queue:
                if deadline_mono is not None and time.monotonic() > deadline_mono:
                    return {"status": "truncated", "path": [], "revision": self._revision}
                curr, path, depth = queue.popleft()
                if depth >= eff_depth:
                    has_more = self._conn.execute(
                        "SELECT 1 FROM hypernym_edges WHERE language = ? AND child = ? LIMIT 1",
                        (language, curr),
                    ).fetchone()
                    if has_more is not None:
                        truncated = True
                    continue
                cur_edges = self._conn.execute(
                    "SELECT parent FROM hypernym_edges WHERE language = ? AND child = ?",
                    (language, curr),
                )
                for (parent_raw,) in cur_edges:
                    if deadline_mono is not None and time.monotonic() > deadline_mono:
                        return {"status": "truncated", "path": [], "revision": self._revision}
                    parent = str(parent_raw)
                    edges_examined += 1
                    if edges_examined > max_edges:
                        return {"status": "truncated", "path": [], "revision": self._revision}
                    if parent == target:
                        return {
                            "status": "true",
                            "path": [*path, parent],
                            "revision": self._revision,
                        }
                    if parent not in visited:
                        if len(visited) >= max_visited:
                            return {"status": "truncated", "path": [], "revision": self._revision}
                        visited.add(parent)
                        queue.append((parent, [*path, parent], depth + 1))
            return {
                "status": "truncated" if truncated else "false",
                "path": [],
                "revision": self._revision,
            }

    def is_a(
        self,
        child: str,
        ancestor: str,
        *,
        language: str = "en",
        max_depth: int = 8,
    ) -> bool:
        """Transitive taxonomic check: is *child* a subtype of *ancestor*?"""
        start = child.strip().lower()
        target = ancestor.strip().lower()
        if not start or not target:
            return False
        if start == target:
            return True
        eff_depth = max(0, int(max_depth))
        with self._write_lock:
            cache_key = (language, start, target, eff_depth, self._revision)
            if cache_key in self._is_a_cache:
                return self._is_a_cache[cache_key]
            res = self.is_a_detailed(start, target, language=language, max_depth=eff_depth)
            matched = res["status"] == "true"
            if len(self._is_a_cache) < 32768:
                self._is_a_cache[cache_key] = matched
            return matched

    def _would_create_hypernym_cycle(
        self,
        language: str,
        child: str,
        parent: str,
        *,
        pending_edges: dict[tuple[str, str], set[str]] | None = None,
        max_visited: int = 100_000,
        edge_budget: list[int] | None = None,
        deadline_mono: float | None = None,
    ) -> bool:
        """Return True if adding ``child -> parent`` closes a cycle (or exceeds bound; fail closed)."""
        if child == parent:
            return True
        visited: set[str] = {parent}
        queue: deque[str] = deque([parent])
        while queue:
            if deadline_mono is not None and time.monotonic() > deadline_mono:
                return True
            if len(visited) >= max_visited:
                # Fail closed: cannot certify acyclicity within bound.
                return True
            cur = queue.popleft()
            db_cur = self._conn.execute(
                "SELECT parent FROM hypernym_edges WHERE language = ? AND child = ?",
                (language, cur),
            )
            for (nxt,) in db_cur:
                if deadline_mono is not None and time.monotonic() > deadline_mono:
                    return True
                if edge_budget is not None:
                    edge_budget[0] -= 1
                    if edge_budget[0] < 0:
                        return True
                nxt_s = str(nxt)
                if nxt_s == child:
                    return True
                if nxt_s not in visited:
                    if len(visited) >= max_visited:
                        return True
                    visited.add(nxt_s)
                    queue.append(nxt_s)
            if pending_edges:
                for nxt_s in pending_edges.get((language, cur), ()):
                    if deadline_mono is not None and time.monotonic() > deadline_mono:
                        return True
                    if edge_budget is not None:
                        edge_budget[0] -= 1
                        if edge_budget[0] < 0:
                            return True
                    if nxt_s == child:
                        return True
                    if nxt_s not in visited:
                        if len(visited) >= max_visited:
                            return True
                        visited.add(nxt_s)
                        queue.append(nxt_s)
        return False

    def _validate_hypernym_batch(
        self,
        edges: list[tuple[str, str, str, str]],
        *,
        max_visited: int = 50_000,
        max_total_edges: int = 200_000,
        deadline_s: float | None = 5.0,
    ) -> bool:
        """Atomically verify the ENTIRE batch + committed DAG contains ZERO cycles (R19)."""
        pending_edges: dict[tuple[str, str], set[str]] = {}
        seen_batch: set[tuple[str, str, str]] = set()
        edge_budget = [max_total_edges]
        deadline_mono = (
            time.monotonic() + deadline_s if deadline_s is not None and deadline_s > 0 else None
        )
        for lang, child, parent, _src in edges:
            if deadline_mono is not None and time.monotonic() > deadline_mono:
                return False
            lang_c = str(lang).strip().lower() or "en"
            child_c = str(child).strip().lower()
            parent_c = str(parent).strip().lower()
            if not child_c or not parent_c or child_c == parent_c:
                return False
            ek = (lang_c, child_c, parent_c)
            if ek in seen_batch:
                continue
            if self._would_create_hypernym_cycle(
                lang_c,
                child_c,
                parent_c,
                pending_edges=pending_edges,
                max_visited=max_visited,
                edge_budget=edge_budget,
                deadline_mono=deadline_mono,
            ):
                return False
            seen_batch.add(ek)
            pending_edges.setdefault((lang_c, child_c), set()).add(parent_c)
        return True

    def upsert_hypernyms(
        self,
        edges: Iterable[tuple[str, str, str, str]],
    ) -> int:
        """Atomically insert ``(language, child, parent, source)`` hypernym edges (all-or-nothing DAG, R19)."""
        raw_edges: list[tuple[str, str, str, str]] = []
        seen_batch: set[tuple[str, str, str]] = set()
        for lang, child, parent, src in edges:
            lang_c = str(lang).strip().lower() or "en"
            child_c = str(child).strip().lower()
            parent_c = str(parent).strip().lower()
            if not child_c or not parent_c or child_c == parent_c:
                return 0
            ek = (lang_c, child_c, parent_c)
            if ek in seen_batch:
                continue
            seen_batch.add(ek)
            raw_edges.append((lang_c, child_c, parent_c, str(src or "")))
        if not raw_edges:
            return 0
        with self._write_lock:
            staged_rev: int | None = None
            with self._write_tx():
                # R19: Validate cycles INSIDE the same write transaction as publication!
                if not self._validate_hypernym_batch(raw_edges):
                    return 0
                before = self._conn.total_changes
                self._conn.executemany(
                    "INSERT OR IGNORE INTO hypernym_edges (language, child, parent, source) "
                    "VALUES (?, ?, ?, ?)",
                    raw_edges,
                )
                inserted = self._conn.total_changes - before
                if inserted > 0:
                    staged_rev = self._stage_revision_in_tx()
            if inserted > 0:
                self._commit_revision_in_ram(staged_rev)
                self._hypernyms_cache.clear()
                self._is_a_cache.clear()
        return inserted

    def upsert_sense(
        self,
        *,
        lemma: str,
        pos: str,
        language: str = "en",
        synset_id: str = "",
        sense_id: str = "",
        definition: str = "",
        domain: str = "general",
        hypernyms: Iterable[str] = (),
        thematic_frames: Iterable[str] = (),
        confidence: float = 0.85,
        status: str = "active",
        provenance: str = "",
    ) -> str:
        """Persist a versioned, sense-keyed record independent of lemma-only collisions."""
        clean_lemma = lemma.strip().lower()
        clean_pos = pos.strip().lower() or "noun"
        clean_lang = language.strip().lower() or "en"
        eff_synset = synset_id.strip() or compute_ontology_sense_id(
            clean_lang, clean_pos, f"{clean_lemma}|{definition.strip().lower()}"
        )
        eff_sense = sense_id.strip() or compute_ontology_sense_id(clean_lang, clean_pos, eff_synset)
        hyps_j = json.dumps(
            [str(h).strip().lower() for h in hypernyms if str(h).strip()],
            ensure_ascii=False,
        )
        frames_j = json.dumps(
            [str(r).strip() for r in thematic_frames if str(r).strip()],
            ensure_ascii=False,
        )
        conf_val = max(0.0, min(1.0, float(confidence)))
        now_ts = time.time()
        with self._write_lock:
            with self._write_tx():
                self._conn.execute(
                    """
                    INSERT INTO lexical_senses (
                        sense_id, synset_id, language, lemma, pos, definition, domain,
                        hypernyms_json, thematic_frames_json, confidence, status,
                        provenance, revision, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
                    ON CONFLICT(sense_id) DO UPDATE SET
                        definition = CASE WHEN excluded.definition != '' THEN excluded.definition ELSE lexical_senses.definition END,
                        hypernyms_json = CASE WHEN excluded.hypernyms_json != '[]' THEN excluded.hypernyms_json ELSE lexical_senses.hypernyms_json END,
                        thematic_frames_json = CASE WHEN excluded.thematic_frames_json != '[]' THEN excluded.thematic_frames_json ELSE lexical_senses.thematic_frames_json END,
                        confidence = excluded.confidence,
                        status = excluded.status,
                        provenance = CASE WHEN excluded.provenance != '' THEN excluded.provenance ELSE lexical_senses.provenance END,
                        revision = lexical_senses.revision + 1,
                        updated_at = excluded.updated_at
                    """,
                    (
                        eff_sense,
                        eff_synset,
                        clean_lang,
                        clean_lemma,
                        clean_pos,
                        definition.strip(),
                        domain.strip() or "general",
                        hyps_j,
                        frames_j,
                        conf_val,
                        status.strip().lower() or "active",
                        provenance.strip(),
                        now_ts,
                    ),
                )
                staged_rev = self._stage_revision_in_tx()
            self._commit_revision_in_ram(staged_rev)
        return eff_sense

    def lookup_senses(
        self,
        lemma: str,
        *,
        language: str = "en",
        include_deprecated: bool = False,
    ) -> list[StoredLexicalSense]:
        """Return distinct versioned senses for *(language, lemma)* ordered by confidence."""
        key = lemma.strip().lower()
        lang_c = language.strip().lower() or "en"
        if not key:
            return []
        with self._write_lock:
            if include_deprecated:
                rows = self._conn.execute(
                    "SELECT sense_id, synset_id, language, lemma, pos, definition, domain, "
                    "hypernyms_json, thematic_frames_json, confidence, status, provenance, revision, updated_at "
                    "FROM lexical_senses WHERE language = ? AND lemma = ? "
                    "ORDER BY confidence DESC, sense_id ASC",
                    (lang_c, key),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT sense_id, synset_id, language, lemma, pos, definition, domain, "
                    "hypernyms_json, thematic_frames_json, confidence, status, provenance, revision, updated_at "
                    "FROM lexical_senses WHERE language = ? AND lemma = ? AND status = 'active' "
                    "ORDER BY confidence DESC, sense_id ASC",
                    (lang_c, key),
                ).fetchall()
        return [
            StoredLexicalSense(
                sense_id=str(r[0]),
                synset_id=str(r[1]),
                language=str(r[2]),
                lemma=str(r[3]),
                pos=str(r[4]),
                definition=str(r[5]),
                domain=str(r[6]),
                hypernyms=tuple(json.loads(r[7] or "[]")),
                thematic_frames=tuple(json.loads(r[8] or "[]")),
                confidence=float(r[9]),
                status=str(r[10]),
                provenance=str(r[11]),
                revision=int(r[12]),
                updated_at=float(r[13]),
            )
            for r in rows
        ]

    def revise_sense(
        self,
        sense_id: str,
        *,
        confidence: float | None = None,
        status: str | None = None,
        definition: str | None = None,
        provenance: str | None = None,
    ) -> bool:
        """Non-destructively revise confidence (including decreases) or deprecate an obsolete sense."""
        with self._write_lock:
            with self._write_tx():
                row = self._conn.execute(
                    "SELECT confidence, status, definition, provenance FROM lexical_senses WHERE sense_id = ?",
                    (sense_id,),
                ).fetchone()
                if row is None:
                    return False
                new_conf = (
                    max(0.0, min(1.0, float(confidence)))
                    if confidence is not None
                    else float(row[0])
                )
                new_status = str(status).strip().lower() if status is not None else str(row[1])
                new_def = str(definition) if definition is not None else str(row[2])
                new_prov = str(provenance) if provenance is not None else str(row[3])
                self._conn.execute(
                    "UPDATE lexical_senses SET confidence = ?, status = ?, definition = ?, "
                    "provenance = ?, revision = revision + 1, updated_at = ? WHERE sense_id = ?",
                    (new_conf, new_status, new_def, new_prov, time.time(), sense_id),
                )
                staged_rev = self._stage_revision_in_tx()
            self._commit_revision_in_ram(staged_rev)
        return True

    def migrate_lexical_entries_to_senses(self, *, limit: int = 50_000) -> int:
        """Idempotently backfill legacy ``lexical_entries`` into sense-keyed ``lexical_senses``."""
        rows = self._conn.execute(
            "SELECT language, lemma, pos, definition, hypernyms_json, thematic_roles_json, domain, source "
            "FROM lexical_entries LIMIT ?",
            (int(limit),),
        ).fetchall()
        migrated = 0
        for lang, lemma, pos, defn, hyp_j, roles_j, domain, src in rows:
            hyps = json.loads(hyp_j or "[]")
            roles = json.loads(roles_j or "[]")
            sid = compute_ontology_sense_id(str(lang), str(pos), f"{lemma}|{defn or domain}")
            exists = self._conn.execute(
                "SELECT 1 FROM lexical_senses WHERE sense_id = ?", (sid,)
            ).fetchone()
            if exists is not None:
                continue
            self.upsert_sense(
                lemma=str(lemma),
                pos=str(pos),
                language=str(lang),
                sense_id=sid,
                synset_id=sid,
                definition=str(defn or ""),
                domain=str(domain or "general"),
                hypernyms=hyps,
                thematic_frames=roles,
                provenance=str(src or "migrated"),
            )
            migrated += 1
        return migrated

    def upsert_semantic_relations(
        self,
        rows: Iterable[tuple[str, str, str, str, float, str]],
    ) -> int:
        """Bulk-upsert `(language, subject, relation, object, weight, source)` commonsense edges."""
        cleaned: list[tuple[str, str, str, str, float, str]] = []
        for lang, subj, rel, obj, wt, src in rows:
            if not (str(subj).strip() and str(rel).strip() and str(obj).strip()):
                continue
            try:
                f_wt = float(wt)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(f_wt):
                continue
            cleaned.append(
                (
                    str(lang).strip().lower() or "en",
                    str(subj).strip().lower(),
                    str(rel).strip(),
                    str(obj).strip().lower(),
                    max(0.0, f_wt),
                    str(src or ""),
                )
            )
        if not cleaned:
            return 0
        staged_rev: int | None = None
        with self._write_lock:
            with self._write_tx():
                changed = 0
                for lang_c, subj_c, rel_c, obj_c, wt_c, src_c in cleaned:
                    key_id = f"{lang_c}\0{subj_c}\0{rel_c}\0{obj_c}"
                    support_changed = False
                    if wt_c <= 0.0:
                        dcur = self._conn.execute(
                            "DELETE FROM ontology_source_support "
                            "WHERE table_name = 'semantic_relations' AND key_id = ? AND source = ?",
                            (key_id, src_c),
                        )
                        support_changed = bool(dcur.rowcount and dcur.rowcount > 0)
                    else:
                        prev_sup = self._conn.execute(
                            "SELECT weight FROM ontology_source_support "
                            "WHERE table_name = 'semantic_relations' AND key_id = ? AND source = ?",
                            (key_id, src_c),
                        ).fetchone()
                        if prev_sup is None or float(prev_sup[0]) != wt_c:
                            self._conn.execute(
                                "INSERT INTO ontology_source_support (table_name, key_id, source, weight) "
                                "VALUES ('semantic_relations', ?, ?, ?) "
                                "ON CONFLICT(table_name, key_id, source) DO UPDATE SET weight = excluded.weight",
                                (key_id, src_c, wt_c),
                            )
                            support_changed = True
                    best = self._conn.execute(
                        "SELECT source, weight FROM ontology_source_support "
                        "WHERE table_name = 'semantic_relations' AND key_id = ? "
                        "ORDER BY weight DESC, source ASC LIMIT 1",
                        (key_id,),
                    ).fetchone()
                    if best is None:
                        cur = self._conn.execute(
                            "DELETE FROM semantic_relations "
                            "WHERE language = ? AND subject = ? AND relation = ? AND object = ?",
                            (lang_c, subj_c, rel_c, obj_c),
                        )
                        if (cur.rowcount and cur.rowcount > 0) or support_changed:
                            changed += 1
                    else:
                        b_src, b_wt = str(best[0]), float(best[1])
                        prev = self._conn.execute(
                            "SELECT weight, source FROM semantic_relations "
                            "WHERE language = ? AND subject = ? AND relation = ? AND object = ?",
                            (lang_c, subj_c, rel_c, obj_c),
                        ).fetchone()
                        if prev is None or float(prev[0]) != b_wt or str(prev[1]) != b_src:
                            self._conn.execute(
                                "INSERT INTO semantic_relations (language, subject, relation, object, weight, source) "
                                "VALUES (?, ?, ?, ?, ?, ?) "
                                "ON CONFLICT(language, subject, relation, object) DO UPDATE SET "
                                "weight = excluded.weight, source = excluded.source",
                                (lang_c, subj_c, rel_c, obj_c, b_wt, b_src),
                            )
                            changed += 1
                        elif support_changed:
                            changed += 1
                if changed > 0:
                    staged_rev = self._stage_revision_in_tx()
            if changed > 0:
                self._commit_revision_in_ram(staged_rev)
                self._relations_cache.clear()
                self._antonym_cache.clear()
        return changed

    def get_relations(
        self,
        concept: str,
        *,
        relation: str | None = None,
        language: str = "en",
        limit: int = 12,
    ) -> list[tuple[str, str, float]]:
        """Return `(relation, object, weight)` commonsense triples for *concept*."""
        key = concept.strip().lower()
        if not key:
            return []
        rel_key = relation.strip() if relation else ""
        cache_key = (language, key, f"{rel_key}:{limit}")
        with self._write_lock:
            if cache_key in self._relations_cache:
                return self._relations_cache[cache_key]
            if rel_key:
                cur = self._conn.execute(
                    """
                    SELECT relation, object, weight
                    FROM semantic_relations
                    WHERE language = ? AND subject = ? AND relation = ?
                    ORDER BY weight DESC, object ASC
                    LIMIT ?
                    """,
                    (language, key, rel_key, int(limit)),
                )
            else:
                cur = self._conn.execute(
                    """
                    SELECT relation, object, weight
                    FROM semantic_relations
                    WHERE language = ? AND subject = ?
                    ORDER BY weight DESC, relation ASC, object ASC
                    LIMIT ?
                    """,
                    (language, key, int(limit)),
                )
            res = [(str(r[0]), str(r[1]), float(r[2])) for r in cur.fetchall()]
            if len(self._relations_cache) < 32768:
                self._relations_cache[cache_key] = res
            return res

    def are_antonyms(
        self,
        term_a: str,
        term_b: str,
        *,
        language: str = "en",
    ) -> bool:
        """Return True if *term_a* and *term_b* are linked via Antonym/DistinctFrom."""
        a = term_a.strip().lower()
        b = term_b.strip().lower()
        if not a or not b or a == b:
            return False
        pair = (a, b) if a < b else (b, a)
        cache_key = (language, pair[0], pair[1])
        with self._write_lock:
            if cache_key in self._antonym_cache:
                return self._antonym_cache[cache_key]
            row = self._conn.execute(
                """
                SELECT 1 FROM semantic_relations
                WHERE language = ? AND relation IN ('Antonym', 'DistinctFrom')
                  AND ((subject = ? AND object = ?) OR (subject = ? AND object = ?))
                LIMIT 1
                """,
                (language, a, b, b, a),
            ).fetchone()
            matched = row is not None
            if len(self._antonym_cache) < 32768:
                self._antonym_cache[cache_key] = matched
            return matched

    def _apply_alignment_support_in_tx(
        self,
        lang_c: str,
        lem_c: str,
        en_c: str,
        conf_c: float,
        src_c: str,
        *,
        whole_alignment: bool = False,
        event_version: int | None = None,
        require_existing: bool = False,
    ) -> bool:
        """Authoritative single-source/whole-alignment support mutation preserving tombstones (R20A)."""
        key_id = f"{lang_c}\0{lem_c}\0{en_c}"
        if require_existing:
            if whole_alignment:
                existing_proj = self._conn.execute(
                    "SELECT 1 FROM concept_alignments WHERE language = ? AND lemma = ? AND en_concept = ?",
                    (lang_c, lem_c, en_c),
                ).fetchone()
                if existing_proj is None:
                    return False
            else:
                # Explicit per-source revision MUST NOT silently create missing source support!
                existing_sup = self._conn.execute(
                    "SELECT 1 FROM ontology_source_support "
                    "WHERE table_name = 'concept_alignments' AND key_id = ? AND source = ?",
                    (key_id, src_c),
                ).fetchone()
                if existing_sup is None:
                    return False

        support_changed = False
        if whole_alignment:
            existing_rows = self._conn.execute(
                "SELECT source, version, revoked, weight FROM ontology_source_support "
                "WHERE table_name = 'concept_alignments' AND key_id = ?",
                (key_id,),
            ).fetchall()
            max_existing_v = max((int(r[1] or 0) for r in existing_rows), default=0)
            if event_version is not None and int(event_version) < max_existing_v:
                # Reject stale whole-alignment override/revocation older than existing source version!
                return False
            eff_v = int(event_version) if event_version is not None else (max_existing_v + 1)
            target_rev = 0 if conf_c > 0.0 else 1
            target_wt = conf_c if conf_c > 0.0 else 0.0
            rev_row = self._conn.execute(
                "SELECT weight, version, revoked FROM ontology_source_support "
                "WHERE table_name = 'concept_alignments' AND key_id = ? AND source = 'revision'",
                (key_id,),
            ).fetchone()
            # Pre-write validation: reject same-version conflicting revision AND ignore exact
            # same-version identical replay BEFORE mutating any per-source support rows!
            if rev_row is not None and event_version is not None:
                rev_wt, rev_v, rev_rev = (
                    float(rev_row[0]),
                    int(rev_row[1] or 0),
                    int(rev_row[2] or 0),
                )
                if int(event_version) == rev_v:
                    if rev_wt != target_wt or rev_rev != target_rev:
                        return False
                    return False

            # All validation passed — now apply tombstone updates + revision row atomically.
            for r_src, r_ver, r_rev, _r_wt in existing_rows:
                if str(r_src) == "revision":
                    continue
                new_src_v = max(int(r_ver or 0), eff_v)
                if int(r_rev or 0) != 1 or new_src_v > int(r_ver or 0):
                    self._conn.execute(
                        "UPDATE ontology_source_support "
                        "SET weight = 0.0, version = ?, revoked = 1 "
                        "WHERE table_name = 'concept_alignments' AND key_id = ? AND source = ?",
                        (new_src_v, key_id, str(r_src)),
                    )
                    support_changed = True
            if rev_row is None:
                self._conn.execute(
                    "INSERT INTO ontology_source_support "
                    "(table_name, key_id, source, weight, version, revoked) "
                    "VALUES ('concept_alignments', ?, 'revision', ?, ?, ?)",
                    (key_id, target_wt, eff_v, target_rev),
                )
                support_changed = True
            elif (
                float(rev_row[0]) != target_wt
                or int(rev_row[2] or 0) != target_rev
                or eff_v > int(rev_row[1] or 0)
            ):
                self._conn.execute(
                    "UPDATE ontology_source_support "
                    "SET weight = ?, version = ?, revoked = ? "
                    "WHERE table_name = 'concept_alignments' AND key_id = ? AND source = 'revision'",
                    (target_wt, max(int(rev_row[1] or 0), eff_v), target_rev, key_id),
                )
                support_changed = True
        elif conf_c <= 0.0:
            prev_sup = self._conn.execute(
                "SELECT weight, version, revoked FROM ontology_source_support "
                "WHERE table_name = 'concept_alignments' AND key_id = ? AND source = ?",
                (key_id, src_c),
            ).fetchone()
            if prev_sup is not None:
                prev_wt, prev_v, prev_rev = (
                    float(prev_sup[0]),
                    int(prev_sup[1] or 0),
                    int(prev_sup[2] or 0),
                )
                # Reject unversioned overwrite of versioned history, stale version, or same-version conflict.
                if event_version is None and prev_v > 0:
                    return False
                if event_version is not None and int(event_version) < prev_v:
                    return False
                if event_version is not None and int(event_version) == prev_v and prev_rev != 1:
                    return False
                eff_v = int(event_version) if event_version is not None else (prev_v + 1)
                if prev_rev != 1 or prev_wt != 0.0 or eff_v > prev_v:
                    self._conn.execute(
                        "UPDATE ontology_source_support "
                        "SET weight = 0.0, version = ?, revoked = 1 "
                        "WHERE table_name = 'concept_alignments' AND key_id = ? AND source = ?",
                        (eff_v, key_id, src_c),
                    )
                    support_changed = True
        else:
            prev_sup = self._conn.execute(
                "SELECT weight, version, revoked FROM ontology_source_support "
                "WHERE table_name = 'concept_alignments' AND key_id = ? AND source = ?",
                (key_id, src_c),
            ).fetchone()
            if prev_sup is not None:
                prev_wt, prev_v, prev_rev = (
                    float(prev_sup[0]),
                    int(prev_sup[1] or 0),
                    int(prev_sup[2] or 0),
                )
                # Reject unversioned overwrite of versioned history, revoked replay, stale, or same-version conflict!
                if event_version is None and prev_v > 0:
                    return False
                if prev_rev == 1 and (event_version is None or int(event_version) <= prev_v):
                    return False
                if event_version is not None and int(event_version) < prev_v:
                    return False
                if (
                    event_version is not None
                    and int(event_version) == prev_v
                    and (prev_wt != conf_c or prev_rev != 0)
                ):
                    return False
                eff_v = int(event_version) if event_version is not None else prev_v
                if prev_rev == 1 or prev_wt != conf_c or eff_v > prev_v:
                    self._conn.execute(
                        "UPDATE ontology_source_support "
                        "SET weight = ?, version = ?, revoked = 0 "
                        "WHERE table_name = 'concept_alignments' AND key_id = ? AND source = ?",
                        (conf_c, eff_v, key_id, src_c),
                    )
                    support_changed = True
            else:
                eff_v = int(event_version) if event_version is not None else 0
                self._conn.execute(
                    "INSERT INTO ontology_source_support "
                    "(table_name, key_id, source, weight, version, revoked) "
                    "VALUES ('concept_alignments', ?, ?, ?, ?, 0)",
                    (key_id, src_c, conf_c, eff_v),
                )
                support_changed = True

        best = self._conn.execute(
            "SELECT source, weight FROM ontology_source_support "
            "WHERE table_name = 'concept_alignments' AND key_id = ? "
            "  AND revoked = 0 AND weight > 0.0 "
            "ORDER BY weight DESC, source ASC LIMIT 1",
            (key_id,),
        ).fetchone()
        proj_changed = False
        if best is None:
            cur = self._conn.execute(
                "DELETE FROM concept_alignments WHERE language = ? AND lemma = ? AND en_concept = ?",
                (lang_c, lem_c, en_c),
            )
            proj_changed = bool(cur.rowcount and cur.rowcount > 0)
        else:
            b_src, b_wt = str(best[0]), float(best[1])
            prev = self._conn.execute(
                "SELECT confidence, source FROM concept_alignments "
                "WHERE language = ? AND lemma = ? AND en_concept = ?",
                (lang_c, lem_c, en_c),
            ).fetchone()
            if prev is None or float(prev[0]) != b_wt or str(prev[1]) != b_src:
                self._conn.execute(
                    "INSERT INTO concept_alignments (language, lemma, en_concept, confidence, source) "
                    "VALUES (?, ?, ?, ?, ?) "
                    "ON CONFLICT(language, lemma, en_concept) DO UPDATE SET "
                    "confidence = excluded.confidence, source = excluded.source",
                    (lang_c, lem_c, en_c, b_wt, b_src),
                )
                proj_changed = True
        return support_changed or proj_changed

    def upsert_concept_alignments(
        self,
        rows: Iterable[tuple[Any, ...]],
    ) -> int:
        """Bulk-upsert `(language, lemma, en_concept, confidence, source[, version])` alignments."""
        cleaned: list[tuple[str, str, str, float, str, int | None]] = []
        for row in rows:
            if len(row) < 5:
                continue
            lang, lemma, en, conf, src = row[0], row[1], row[2], row[3], row[4]
            ver_raw = row[5] if len(row) >= 6 else None
            if not (str(lang).strip() and str(lemma).strip() and str(en).strip()):
                continue
            try:
                f_conf = float(conf)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(f_conf):
                continue
            ver_val: int | None = None
            if ver_raw is not None:
                if isinstance(ver_raw, bool):
                    continue
                try:
                    ver_val = int(ver_raw)
                except (TypeError, ValueError):
                    continue
                if ver_val < 0:
                    continue
            cleaned.append(
                (
                    str(lang).strip().lower(),
                    str(lemma).strip().lower(),
                    str(en).strip().lower(),
                    max(0.0, min(1.0, f_conf)),
                    str(src or ""),
                    ver_val,
                )
            )
        if not cleaned:
            return 0
        with self._write_lock:
            staged_rev: int | None = None
            with self._write_tx():
                changed = 0
                for lang_c, lem_c, en_c, conf_c, src_c, ver_c in cleaned:
                    if self._apply_alignment_support_in_tx(
                        lang_c, lem_c, en_c, conf_c, src_c, event_version=ver_c
                    ):
                        changed += 1
                if changed > 0:
                    staged_rev = self._stage_revision_in_tx()
            if changed > 0:
                self._commit_revision_in_ram(staged_rev)
                self._align_cache.clear()
        return changed

    def revise_concept_alignment(
        self,
        *,
        language: str,
        lemma: str,
        en_concept: str,
        new_confidence: float,
        source: str | None = None,
        version: int | None = None,
    ) -> bool:
        """Atomically revise/revoke an existing alignment (``source=None`` = whole alignment) (R20A)."""
        lang_c = language.strip().lower()
        lem_c = lemma.strip().lower()
        en_c = en_concept.strip().lower()
        if not lang_c or not lem_c or not en_c:
            return False
        try:
            f_conf = float(new_confidence)
        except (TypeError, ValueError):
            return False
        if not math.isfinite(f_conf):
            return False
        ver_val: int | None = None
        if version is not None:
            if isinstance(version, bool):
                return False
            try:
                ver_val = int(version)
            except (TypeError, ValueError):
                return False
            if ver_val < 0:
                return False
        conf_c = max(0.0, min(1.0, f_conf))
        whole = source is None
        src_c = "" if source is None else str(source)
        with self._write_lock:
            staged_rev: int | None = None
            with self._write_tx():
                changed = self._apply_alignment_support_in_tx(
                    lang_c,
                    lem_c,
                    en_c,
                    conf_c,
                    src_c,
                    whole_alignment=whole,
                    event_version=ver_val,
                    require_existing=True,
                )
                if changed:
                    staged_rev = self._stage_revision_in_tx()
            if changed:
                self._commit_revision_in_ram(staged_rev)
                self._align_cache.clear()
                return True
        return False

    def list_alignments(
        self, lemma: str, *, language: str, limit: int = 10
    ) -> list[ConceptAlignmentCandidate]:
        """Return all ranked alternative alignments for *(language, lemma)*."""
        key = lemma.strip().lower()
        lang_c = language.strip().lower()
        if not key:
            return []
        with self._write_lock:
            rows = self._conn.execute(
                "SELECT language, lemma, en_concept, confidence, source "
                "FROM concept_alignments WHERE language = ? AND lemma = ? "
                "ORDER BY confidence DESC, en_concept ASC LIMIT ?",
                (lang_c, key, int(limit)),
            ).fetchall()
        return [
            ConceptAlignmentCandidate(
                language=str(r[0]),
                lemma=str(r[1]),
                en_concept=str(r[2]),
                confidence=float(r[3]),
                source=str(r[4]),
            )
            for r in rows
        ]

    def align_to_english(self, lemma: str, *, language: str) -> str | None:
        """Return the highest-confidence English HCIR concept aligned to *lemma*."""
        key = lemma.strip().lower()
        if not key:
            return None
        cache_key = (language, key)
        with self._write_lock:
            if cache_key in self._align_cache:
                return self._align_cache[cache_key]
            row = self._conn.execute(
                """
                SELECT ca.en_concept
                FROM concept_alignments AS ca
                LEFT JOIN lexical_entries AS le
                  ON le.language = 'en' AND le.lemma = ca.en_concept
                WHERE ca.language = ? AND ca.lemma = ?
                GROUP BY ca.en_concept, ca.confidence
                ORDER BY ca.confidence DESC, COALESCE(MAX(le.frequency), 0) DESC, LENGTH(ca.en_concept) ASC, ca.en_concept ASC
                LIMIT 1
                """,
                (language, key),
            ).fetchone()
            res = str(row[0]) if row else None
            if len(self._align_cache) < 32768:
                self._align_cache[cache_key] = res
            return res

    def align_from_english(
        self,
        en_concept: str,
        *,
        language: str,
        limit: int = 5,
    ) -> list[str]:
        """Return target-language lemmas aligned to *en_concept* ordered by confidence."""
        key = en_concept.strip().lower()
        if not key:
            return []
        with self._write_lock:
            rows = self._conn.execute(
                """
                SELECT lemma FROM concept_alignments
                WHERE language = ? AND en_concept = ?
                ORDER BY confidence DESC, lemma ASC
                LIMIT ?
                """,
                (language, key, int(limit)),
            ).fetchall()
        return [str(r[0]) for r in rows]

    def upsert_surface_forms(
        self,
        rows: Iterable[tuple[str, str, str, str, str]],
    ) -> int:
        """Bulk-insert `(language, surface, lemma, pos, tags_json)` inflection mappings."""
        cleaned = [
            (
                str(lang).strip().lower() or "en",
                str(surface).strip().lower(),
                str(lemma).strip().lower(),
                str(pos or "").strip().lower(),
                str(tags or "[]"),
            )
            for lang, surface, lemma, pos, tags in rows
            if str(surface).strip() and str(lemma).strip()
        ]
        if not cleaned:
            return 0
        staged_rev: int | None = None
        with self._write_lock:
            with self._write_tx():
                before = self._conn.total_changes
                self._conn.executemany(
                    """
                    INSERT OR IGNORE INTO surface_forms (language, surface, lemma, pos, tags_json)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    cleaned,
                )
                inserted = self._conn.total_changes - before
                if inserted > 0:
                    staged_rev = self._stage_revision_in_tx()
            if inserted > 0:
                self._commit_revision_in_ram(staged_rev)
                self._surface_cache.clear()
        return inserted

    def lemmatize_surface(self, surface: str, *, language: str = "en") -> list[tuple[str, str]]:
        """Return `(lemma, pos)` pairs for an inflected *surface* form."""
        key = surface.strip().lower()
        if not key:
            return []
        cache_key = (language, key)
        with self._write_lock:
            if cache_key in self._surface_cache:
                return self._surface_cache[cache_key]
            rows = self._conn.execute(
                "SELECT lemma, pos FROM surface_forms WHERE language = ? AND surface = ?",
                (language, key),
            ).fetchall()
            res = [(str(r[0]), str(r[1])) for r in rows]
            if len(self._surface_cache) < 32768:
                self._surface_cache[cache_key] = res
            return res

    def upsert_transliterations(
        self,
        rows: Iterable[tuple[str, str, str, int, str]],
    ) -> int:
        """Bulk-upsert `(language, romanized, native, count, source)` mappings."""
        cleaned = [
            (
                str(lang).strip().lower(),
                str(rom).strip().lower(),
                str(nat).strip(),
                int(cnt),
                str(src or ""),
            )
            for lang, rom, nat, cnt, src in rows
            if str(rom).strip() and str(nat).strip()
        ]
        if not cleaned:
            return 0
        staged_rev: int | None = None
        with self._write_lock:
            with self._write_tx():
                before = self._conn.total_changes
                self._conn.executemany(
                    """
                    INSERT INTO transliterations (language, romanized, native, count, source)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(language, romanized, native) DO UPDATE SET
                        count = MAX(transliterations.count, excluded.count),
                        source = excluded.source
                    WHERE transliterations.count < excluded.count
                       OR transliterations.source != excluded.source
                    """,
                    cleaned,
                )
                changed = self._conn.total_changes - before
                if changed > 0:
                    staged_rev = self._stage_revision_in_tx()
            if changed > 0:
                self._commit_revision_in_ram(staged_rev)
                self._translit_cache.clear()
        return changed

    def transliterate_romanized(
        self,
        token: str,
        *,
        language: str,
        limit: int = 3,
    ) -> list[str]:
        """Return top native-script candidates for a romanized *token* ordered by attestation count."""
        key = token.strip().lower()
        if not key:
            return []
        cache_key = (language, key)
        with self._write_lock:
            if cache_key in self._translit_cache:
                return self._translit_cache[cache_key][:limit]
            rows = self._conn.execute(
                """
                SELECT native FROM transliterations
                WHERE language = ? AND romanized = ?
                ORDER BY count DESC, LENGTH(native) ASC, native ASC
                LIMIT 8
                """,
                (language, key),
            ).fetchall()
            res = [str(r[0]) for r in rows]
            if len(self._translit_cache) < 32768:
                self._translit_cache[cache_key] = res
            return res[:limit]

    def record_thematic_roles(
        self,
        role_map: Mapping[str, Iterable[str]],
        *,
        language: str = "en",
        source: str = "verb_frames",
    ) -> int:
        """Merge thematic role lists into verb entries in `lexical_entries`."""
        if not role_map:
            return 0
        rows_to_upsert: list[tuple[str, str, str, str, str, str, str, str, str, int]] = []
        norm_map = {
            str(verb).strip().lower(): sorted({str(r).strip() for r in roles if str(r).strip()})
            for verb, roles in role_map.items()
            if str(verb).strip()
        }
        verbs = list(norm_map.keys())
        existing_roles: dict[tuple[str, str], list[str]] = {}
        existing_pos: dict[str, str] = {}
        for start in range(0, len(verbs), 850):
            batch = verbs[start : start + 850]
            placeholders = ",".join("?" for _ in batch)
            cur = self._conn.execute(
                f"SELECT lemma, pos, thematic_roles_json FROM lexical_entries "  # nosec B608
                f"WHERE language = ? AND pos IN ('v', 'verb') AND lemma IN ({placeholders})",
                (language, *batch),
            )
            for lemma, pos, raw_roles in cur.fetchall():
                try:
                    parsed = json.loads(raw_roles) if raw_roles else []
                except json.JSONDecodeError:
                    parsed = []
                existing_roles[(str(lemma), str(pos))] = [str(r) for r in parsed]
                existing_pos.setdefault(str(lemma), str(pos))

        updated = 0
        with self._write_lock:
            with self._write_tx():
                for verb, new_roles in norm_map.items():
                    if not new_roles:
                        continue
                    pos = existing_pos.get(verb, "verb")
                    prev = existing_roles.get((verb, pos), [])
                    merged = sorted(set(prev) | set(new_roles))
                    if merged == prev and (verb, pos) in existing_roles:
                        continue
                    rows_to_upsert.append(
                        (
                            language,
                            verb,
                            pos,
                            "",
                            "[]",
                            "[]",
                            json.dumps(merged, ensure_ascii=False),
                            "general",
                            source,
                            0,
                        )
                    )
                if rows_to_upsert:
                    self._conn.executemany(
                        """
                        INSERT INTO lexical_entries (
                            language, lemma, pos, definition,
                            hypernyms_json, synonyms_json, thematic_roles_json, domain, source, frequency
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(language, lemma, pos) DO UPDATE SET
                            thematic_roles_json = excluded.thematic_roles_json
                        """,
                        rows_to_upsert,
                    )
                    updated = len(rows_to_upsert)
                staged_rev = self._stage_revision_in_tx() if rows_to_upsert else None
            if updated:
                self._commit_revision_in_ram(staged_rev)
                self._lookup_cache.clear()
        return updated

    def stats(self) -> dict[str, Any]:
        entries = self._conn.execute("SELECT COUNT(*) FROM lexical_entries").fetchone()[0]
        unique_lemmas = self._conn.execute(
            "SELECT COUNT(DISTINCT lemma) FROM lexical_entries"
        ).fetchone()[0]
        edges = self._conn.execute("SELECT COUNT(*) FROM hypernym_edges").fetchone()[0]
        semantic_relations = self._conn.execute(
            "SELECT COUNT(*) FROM semantic_relations"
        ).fetchone()[0]
        concept_alignments = self._conn.execute(
            "SELECT COUNT(*) FROM concept_alignments"
        ).fetchone()[0]
        surface_forms = self._conn.execute("SELECT COUNT(*) FROM surface_forms").fetchone()[0]
        transliterations = self._conn.execute("SELECT COUNT(*) FROM transliterations").fetchone()[0]
        by_lang = dict(
            self._conn.execute(
                "SELECT language, COUNT(*) FROM lexical_entries GROUP BY language"
            ).fetchall()
        )
        return {
            "entries": entries,
            "unique_lemmas": unique_lemmas,
            "hypernym_edges": edges,
            "semantic_relations": semantic_relations,
            "concept_alignments": concept_alignments,
            "surface_forms": surface_forms,
            "transliterations": transliterations,
            "by_language": by_lang,
            "db_path": str(self.db_path),
        }

    def iter_external_sqlite_rows(
        self,
        db_path: Path | str,
        *,
        table: str,
        columns: tuple[str, ...],
    ) -> list[tuple[Any, ...]]:
        """Read rows from an external SQLite file via ``ATTACH DATABASE`` within this store."""
        ident_re = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
        if not ident_re.fullmatch(table):
            raise ValueError(f"Invalid SQLite table name: {table!r}")
        if not columns or not all(ident_re.fullmatch(c) for c in columns):
            raise ValueError(f"Invalid SQLite column list: {columns!r}")

        if self._conn.in_transaction:
            self._conn.commit()
        col_sql = ", ".join(columns)
        self._conn.execute("ATTACH DATABASE ? AS ext_dict", (str(db_path),))
        try:
            return list(
                self._conn.execute(f"SELECT {col_sql} FROM ext_dict.{table}").fetchall()  # nosec B608
            )
        finally:
            if self._conn.in_transaction:
                self._conn.commit()
            self._conn.execute("DETACH DATABASE ext_dict")

    def optimize(self, *, vacuum: bool = False) -> None:
        """Checkpoint WAL, refresh SQLite query-planner statistics, and optionally compact."""
        self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        self._conn.execute("PRAGMA optimize;")
        self._conn.execute("ANALYZE;")
        if vacuum:
            self._conn.execute("VACUUM;")
            self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")

    def close(self) -> None:
        self._conn.close()
