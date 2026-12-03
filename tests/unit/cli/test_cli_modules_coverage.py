"""Unit tests for CLI/persistence modules — backup."""

from hbllm.persistence.backup import BackupManager, BackupManifest


class TestBackupManifest:
    def test_creation(self):
        manifest = BackupManifest(
            backup_id="b1",
            created_at="2024-01-01T00:00:00",
            data_dir="/tmp/data",
            files=[],
            total_size=0,
            checksum="abc123",
        )
        assert manifest.backup_id == "b1"

    def test_to_dict(self):
        manifest = BackupManifest(
            backup_id="b1",
            created_at="2024-01-01",
            data_dir="/tmp",
            files=[],
            total_size=0,
            checksum="abc",
        )
        d = manifest.to_dict()
        assert "backup_id" in d

    def test_from_dict(self):
        manifest = BackupManifest(
            backup_id="b1",
            created_at="2024-01-01",
            data_dir="/tmp",
            files=[],
            total_size=0,
            checksum="abc",
        )
        d = manifest.to_dict()
        restored = BackupManifest.from_dict(d)
        assert restored.backup_id == "b1"

    def test_to_json(self):
        manifest = BackupManifest(
            backup_id="b1",
            created_at="2024-01-01",
            data_dir="/tmp",
            files=[],
            total_size=0,
            checksum="abc",
        )
        j = manifest.to_json()
        assert isinstance(j, str)


class TestBackupManager:
    def test_init(self, tmp_path):
        manager = BackupManager(
            data_dir=tmp_path / "data",
            backup_dir=tmp_path / "backups",
        )
        assert manager is not None

    def test_list_backups_empty(self, tmp_path):
        manager = BackupManager(
            data_dir=tmp_path / "data",
            backup_dir=tmp_path / "backups",
        )
        backups = manager.list_backups()
        assert backups == []

    def test_stats_property(self, tmp_path):
        manager = BackupManager(
            data_dir=tmp_path / "data",
            backup_dir=tmp_path / "backups",
        )
        s = manager.stats
        assert isinstance(s, dict)
