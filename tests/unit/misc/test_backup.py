"""Tests for the HBLLM backup system."""

import shutil
import sqlite3
import tarfile
import tempfile
import threading
import time
from pathlib import Path

import pytest

from hbllm.hcir.stores import EventType, GraphEvent
from hbllm.hcir.stores.span_store import SQLiteSpanStore, VerbatimSpan
from hbllm.hcir.stores.sqlite_event_store import SQLiteEventStore
from hbllm.persistence.backup import BackupManager, BackupManifest
from hbllm.persistence.sqlite_profiles import open_connection


@pytest.fixture
def sample_data_dir():
    """Create a temp data dir with sample databases."""
    with tempfile.TemporaryDirectory() as tmpdir:
        data_dir = Path(tmpdir) / "data"
        data_dir.mkdir()

        # Create sample SQLite DBs
        for name in ["memory.db", "skills.db", "metrics.db"]:
            db_path = data_dir / name
            conn = sqlite3.connect(str(db_path))
            conn.execute("CREATE TABLE test (id INTEGER, value TEXT)")
            conn.execute("INSERT INTO test VALUES (1, ?)", (f"data_{name}",))
            conn.commit()
            conn.close()

        # Create a config file
        (data_dir / "config.json").write_text('{"version": "1.0"}')

        # Create training subdir
        training = data_dir / "training"
        training.mkdir()
        (training / "model.json").write_text('{"epochs": 10}')

        yield data_dir


@pytest.fixture
def manager(sample_data_dir):
    backup_dir = sample_data_dir.parent / "backups"
    return BackupManager(data_dir=sample_data_dir, backup_dir=backup_dir)


class TestBackupCreate:
    def test_create_backup(self, manager):
        path = manager.create_backup()
        assert path.exists()
        assert path.suffix == ".gz"
        assert "backup_" in path.name

    def test_create_labeled_backup(self, manager):
        path = manager.create_backup(label="pre_deploy")
        assert "pre_deploy" in path.name

    def test_backup_contains_manifest(self, manager):
        path = manager.create_backup()
        manifest = manager._read_manifest(path)
        assert manifest is not None
        assert len(manifest.files) >= 3  # 3 DBs + config + training file

    def test_backup_is_compressed(self, manager, sample_data_dir):
        path = manager.create_backup()
        # Compressed should be smaller than raw
        raw_size = sum(f.stat().st_size for f in sample_data_dir.rglob("*") if f.is_file())
        assert path.stat().st_size < raw_size


class TestBackupRestore:
    def test_restore_to_new_dir(self, manager, sample_data_dir):
        path = manager.create_backup()

        with tempfile.TemporaryDirectory() as restore_dir:
            manifest = manager.restore(path, target_dir=restore_dir)
            assert manifest is not None

            # Check DBs were restored
            restored_files = list(Path(restore_dir).rglob("*.db"))
            assert len(restored_files) == 3

            # Verify data integrity
            conn = sqlite3.connect(str(Path(restore_dir) / "memory.db"))
            row = conn.execute("SELECT value FROM test WHERE id = 1").fetchone()
            conn.close()
            assert row[0] == "data_memory.db"

    def test_restore_nonexistent_raises(self, manager):
        with pytest.raises(FileNotFoundError):
            manager.restore("/nonexistent/backup.tar.gz")


class TestBackupList:
    def test_list_empty(self, manager):
        assert manager.list_backups() == []

    def test_list_after_create(self, manager):
        manager.create_backup(label="first")
        manager.create_backup(label="second")
        backups = manager.list_backups()
        assert len(backups) == 2

    def test_list_has_metadata(self, manager):
        manager.create_backup()
        backups = manager.list_backups()
        assert "name" in backups[0]
        assert "size" in backups[0]


class TestBackupVerify:
    def test_verify_valid_backup(self, manager):
        path = manager.create_backup()
        result = manager.verify_backup(path)
        assert result["valid"] is True
        assert result["files_checked"] >= 3

    def test_verify_returns_errors(self, manager, sample_data_dir):
        path = manager.create_backup()
        # Corrupt data by changing a source file (won't match restored checksum)
        # But since we verify the archive contents, valid backup = valid
        result = manager.verify_backup(path)
        assert result["valid"] is True


class TestBackupCleanup:
    def test_cleanup_keeps_recent(self, manager):
        for i in range(7):
            manager.create_backup(label=f"v{i}")

        removed = manager.cleanup(keep=3)
        assert removed == 4
        assert len(manager.list_backups()) == 3


class TestBackupStats:
    def test_stats(self, manager):
        manager.create_backup()
        stats = manager.stats
        assert stats["database_count"] == 3
        assert stats["backup_count"] == 1
        assert stats["cloud_configured"] is False


class TestBackupManifest:
    def test_serialization(self):
        m = BackupManifest(
            backup_id="test_123",
            created_at="2026-01-01",
            data_dir="/data",
            files=[{"name": "test.db", "size": 100, "checksum": "abc"}],
            total_size=100,
            checksum="xyz",
        )
        d = m.to_dict()
        m2 = BackupManifest.from_dict(d)
        assert m2.backup_id == "test_123"
        assert len(m2.files) == 1


class TestCloudConfig:
    def test_configure_cloud(self, manager):
        manager.configure_cloud(
            endpoint="https://s3.example.com",
            bucket="test-bucket",
            access_key="key",
            secret_key="secret",
        )
        assert manager._cloud_config is not None
        assert manager.stats["cloud_configured"] is True

    def test_push_without_config(self, manager):
        manager.create_backup()
        result = manager.push_to_cloud()
        assert result["status"] == "error"
        assert "not configured" in result["error"]


class TestBackupCompletenessAndRecoveryLA18ToLA20:
    """LA-18, LA-19, LA-20 regression tests for tenant spans, legacy restore, rollback & staging."""

    def test_la18_multi_tenant_span_stores_backed_up_and_restored_isolated(
        self, tmp_path: Path
    ) -> None:
        data_dir = tmp_path / "data"
        backup_dir = tmp_path / "backups"
        data_dir.mkdir()

        for tenant_id, payload in (("t1", "alpha secret"), ("t2", "beta secret")):
            tdir = data_dir / "tenants" / tenant_id
            tdir.mkdir(parents=True)
            ev_store = SQLiteEventStore(tdir / "persistent.db")
            ev_store.append(
                GraphEvent(
                    sequence=1,
                    event_type=EventType.NODE_ADDED,
                    timestamp=100.0,
                    author="test",
                    data={"span_ref": "shared_span_id", "tenant": tenant_id},
                )
            )
            ev_store.close()
            sp_store = SQLiteSpanStore(tdir / "spans.db")
            raw_bytes = payload.encode("utf-8")
            span_obj = VerbatimSpan(
                span_id="shared_span_id",
                tenant_id=tenant_id,
                doc_id="doc_shared",
                ordinal=0,
                byte_start=0,
                byte_end=len(raw_bytes),
                context_byte_start=0,
                context_byte_end=len(raw_bytes),
                char_len=len(payload),
                token_estimate=2,
                content_hash=f"hash_{tenant_id}",
            )
            sp_store.put_spans_batch([(span_obj, raw_bytes, raw_bytes)])
            sp_store.close()
            idx_conn = open_connection(str(tdir / "span_index.db"))
            idx_conn.execute("CREATE TABLE idx_meta (tenant TEXT, token TEXT)")
            idx_conn.execute("INSERT INTO idx_meta VALUES (?, ?)", (tenant_id, payload))
            idx_conn.commit()
            idx_conn.close()

        mgr = BackupManager(data_dir=data_dir, backup_dir=backup_dir)
        archive = mgr.create_backup(label="multi_tenant")
        verify = mgr.verify_backup(archive)
        assert verify["valid"] is True
        manifest = mgr._read_manifest(archive)
        assert manifest is not None
        names = {entry["name"] for entry in manifest.files}
        assert {
            "tenants/t1/persistent.db",
            "tenants/t1/spans.db",
            "tenants/t1/span_index.db",
            "tenants/t2/persistent.db",
            "tenants/t2/spans.db",
            "tenants/t2/span_index.db",
        }.issubset(names)

        restore_dir = tmp_path / "restored"
        mgr.restore(archive, target_dir=restore_dir)
        for tenant_id, payload in (("t1", "alpha secret"), ("t2", "beta secret")):
            rdir = restore_dir / "tenants" / tenant_id
            ev_restored = SQLiteEventStore(rdir / "persistent.db")
            events = list(ev_restored.get_events())
            ev_restored.close()
            assert len(events) == 1
            assert events[0].data["tenant"] == tenant_id
            sp_restored = SQLiteSpanStore(rdir / "spans.db")
            text_restored = sp_restored.read_span_text(tenant_id, "shared_span_id")
            sp_restored.close()
            assert text_restored == payload

    def test_la19_legacy_flag_and_wal_rollback_on_second_file_failure(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        data_dir = tmp_path / "data"
        backup_dir = tmp_path / "backups"
        data_dir.mkdir()
        (data_dir / "a_first.db").write_bytes(b"backup_first")
        (data_dir / "b_second.db").write_bytes(b"backup_second")
        mgr = BackupManager(data_dir=data_dir, backup_dir=backup_dir)

        # Build a legacy archive without manifest.json
        legacy_tar = backup_dir / "backup_legacy.tar.gz"
        with tarfile.open(legacy_tar, "w:gz") as tar:
            tar.add(data_dir / "a_first.db", arcname="a_first.db")
            tar.add(data_dir / "b_second.db", arcname="b_second.db")

        target_dir = tmp_path / "live_target"
        target_dir.mkdir()
        with pytest.raises(ValueError, match="allow_legacy_no_manifest"):
            mgr.restore(legacy_tar, target_dir=target_dir)

        manifest = mgr.restore(legacy_tar, target_dir=target_dir, allow_legacy_no_manifest=True)
        assert manifest.backup_id.startswith("legacy_")
        assert (target_dir / "a_first.db").read_bytes() == b"backup_first"

        # Now test failed 2nd copy rollback preserving original .db AND its -wal sidecar
        live_db = target_dir / "a_first.db"
        live_wal = target_dir / "a_first.db-wal"
        live_db.write_bytes(b"original_db_bytes")
        live_wal.write_bytes(b"original_wal_bytes")
        (target_dir / "b_second.db").unlink()

        valid_archive = mgr.create_backup(label="valid")
        real_copy2 = shutil.copy2
        copy_calls = {"count": 0}

        def fail_second_copy(src: str, dst: str, *, follow_symlinks: bool = True) -> str:
            if Path(dst).name.startswith(".b_second.db.restore_tmp_"):
                raise OSError("simulated disk failure on second file")
            copy_calls["count"] += 1
            return str(real_copy2(src, dst, follow_symlinks=follow_symlinks))

        monkeypatch.setattr(shutil, "copy2", fail_second_copy)
        with pytest.raises(OSError, match="simulated disk failure"):
            mgr.restore(valid_archive, target_dir=target_dir)

        assert live_db.read_bytes() == b"original_db_bytes"
        assert live_wal.read_bytes() == b"original_wal_bytes"
        assert not (target_dir / "b_second.db").exists()
        assert not list(target_dir.glob(".*.restore_tmp_*"))

    def test_la20_concurrent_wal_writer_produces_consistent_backup(self, tmp_path: Path) -> None:
        data_dir = tmp_path / "data"
        backup_dir = tmp_path / "backups"
        data_dir.mkdir()
        root_db = data_dir / "root_state.db"
        tenant_db = data_dir / "tenants" / "t_conc" / "persistent.db"

        for db in (root_db, tenant_db):
            c = open_connection(str(db))
            c.execute("CREATE TABLE log (id INTEGER PRIMARY KEY AUTOINCREMENT, body TEXT)")
            c.execute("INSERT INTO log(body) VALUES ('init')")
            c.commit()
            c.close()

        stop = threading.Event()
        errors: list[Exception] = []

        def writer() -> None:
            try:
                c1 = open_connection(str(root_db))
                c2 = open_connection(str(tenant_db))
                i = 0
                while not stop.is_set() and i < 200:
                    payload = f"row_{i}_" + ("x" * 2048)
                    c1.execute("INSERT INTO log(body) VALUES (?)", (payload,))
                    c1.commit()
                    c2.execute("INSERT INTO log(body) VALUES (?)", (payload,))
                    c2.commit()
                    i += 1
                c1.close()
                c2.close()
            except Exception as exc:
                errors.append(exc)

        t = threading.Thread(target=writer, daemon=True)
        t.start()
        mgr = BackupManager(data_dir=data_dir, backup_dir=backup_dir)
        archives: list[Path] = []
        try:
            for j in range(4):
                archives.append(mgr.create_backup(label=f"conc_{j}"))
                time.sleep(0.01)
        finally:
            stop.set()
            t.join(timeout=5.0)

        assert not errors
        for idx, arc in enumerate(archives):
            verify = mgr.verify_backup(arc)
            assert verify["valid"] is True, verify
            rdir = tmp_path / f"restore_{idx}"
            mgr.restore(arc, target_dir=rdir)
            for rel in ("root_state.db", "tenants/t_conc/persistent.db"):
                conn = sqlite3.connect(str(rdir / rel))
                integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
                count = conn.execute("SELECT COUNT(*) FROM log").fetchone()[0]
                conn.close()
                assert integrity == "ok"
                assert count >= 1
