"""
HBLLM Core Backup System — Snapshot, compress, and restore all knowledge bases.

Backs up all SQLite databases in the data directory to:
- Local compressed archives (.tar.gz)
- Cloud storage (S3-compatible) for disaster recovery

Usage:
    from hbllm.persistence.backup import BackupManager

    manager = BackupManager(data_dir="./data")

    # Local backup
    path = manager.create_backup()

    # Restore from backup
    manager.restore(path)

    # Cloud backup (S3-compatible)
    manager.configure_cloud(
        endpoint="https://s3.amazonaws.com",
        bucket="hbllm-backups",
        access_key="...",
        secret_key="...",
    )
    manager.push_to_cloud()

CLI:
    hbllm backup create
    hbllm backup restore <path>
    hbllm backup list
    hbllm backup push --bucket hbllm-backups
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import shutil
import tarfile
import tempfile
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Any, cast

from hbllm.persistence.sqlite_profiles import SQLiteProfile, open_connection

logger = logging.getLogger(__name__)

# Default data directory relative to core
_DEFAULT_DATA_DIR = Path(__file__).parent.parent / "data"
_BACKUP_DIR_NAME = "backups"

# Files to include in backup (glob patterns)
_DB_PATTERNS = ["*.db"]
_EXTRA_PATTERNS = ["*.json", "*.yaml", "*.yml"]
_SQLITE_HEADER = b"SQLite format 3\x00"
_SQLITE_SIDECAR_SUFFIXES = ("-wal", "-shm", "-journal")
_BACKUP_SNAPSHOT_PROFILE = SQLiteProfile(
    journal_mode="DELETE",
    synchronous="NORMAL",
)


class BackupManifest:
    """Metadata about a backup snapshot."""

    def __init__(
        self,
        backup_id: str,
        created_at: str,
        data_dir: str,
        files: list[dict[str, Any]],
        total_size: int,
        checksum: str,
    ):
        self.backup_id = backup_id
        self.created_at = created_at
        self.data_dir = data_dir
        self.files = files
        self.total_size = total_size
        self.checksum = checksum

    def to_dict(self) -> dict:
        return {
            "backup_id": self.backup_id,
            "created_at": self.created_at,
            "data_dir": self.data_dir,
            "files": self.files,
            "total_size": self.total_size,
            "checksum": self.checksum,
        }

    @classmethod
    def from_dict(cls, d: dict) -> BackupManifest:
        return cls(**d)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)


class BackupManager:
    """
    Manages backup and restore of HBLLM knowledge bases.

    Supports:
    - Full snapshot backups (all .db files)
    - Compressed archives (.tar.gz)
    - Manifest tracking with checksums
    - Cloud push/pull (S3-compatible)
    - Point-in-time restore
    """

    def __init__(
        self,
        data_dir: str | Path | None = None,
        backup_dir: str | Path | None = None,
    ):
        self.data_dir = Path(data_dir) if data_dir else _DEFAULT_DATA_DIR
        self.backup_dir = (
            Path(backup_dir) if backup_dir else self.data_dir.parent / _BACKUP_DIR_NAME
        )
        self.backup_dir.mkdir(parents=True, exist_ok=True)

        # Cloud config
        self._cloud_config: dict[str, str] | None = None

    # ── Local Backup ──────────────────────────────────────────────────────

    def create_backup(self, label: str = "") -> Path:
        """
        Create a full backup of all data files.

        Args:
            label: Optional human-readable label for the backup

        Returns:
            Path to the created backup archive
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        backup_id = f"backup_{timestamp}"
        if label:
            if (
                "/" in label
                or "\\" in label
                or ".." in label
                or any(ord(ch) < 32 or ord(ch) == 127 for ch in label)
            ):
                raise ValueError(f"Invalid backup label: {label!r}")
            backup_id = f"{backup_id}_{label}"

        archive_path = (self.backup_dir / f"{backup_id}.tar.gz").resolve()
        if not archive_path.is_relative_to(self.backup_dir.resolve()):
            raise ValueError(f"Backup archive path escapes backup directory: {archive_path}")

        file_paths = self._collect_backup_files()
        if not file_paths:
            raise FileNotFoundError(f"No files found to back up in {self.data_dir}")

        # Stage online SQLite snapshots (and immutable copies of non-SQLite files)
        # BEFORE computing checksums or writing the tar archive so concurrent
        # writers cannot invalidate manifests or produce torn database pages.
        with tempfile.TemporaryDirectory(dir=self.backup_dir) as tmp:
            staging = Path(tmp)
            sources: dict[Path, Path] = {}
            for path in file_paths:
                relative = path.relative_to(self.data_dir)
                snapshot = staging / relative
                snapshot.parent.mkdir(parents=True, exist_ok=True)
                if self._is_sqlite_file(path):
                    with (
                        closing(open_connection(str(path))) as source,
                        closing(
                            open_connection(str(snapshot), profile=_BACKUP_SNAPSHOT_PROFILE)
                        ) as destination,
                    ):
                        source.backup(destination)
                else:
                    shutil.copy2(path, snapshot)
                sources[relative] = snapshot

            files_info = [
                {
                    "name": relative.as_posix(),
                    "size": path.stat().st_size,
                    "checksum": self._file_checksum(path),
                }
                for relative, path in sorted(sources.items(), key=lambda kv: kv[0].as_posix())
            ]
            total_size = sum(cast(int, f["size"]) for f in files_info)
            aggregate_checksum = self._aggregate_manifest_checksum(files_info)
            pending = staging / "archive.tar.gz"
            with tarfile.open(pending, "w:gz") as tar:
                for relative, path in sorted(sources.items(), key=lambda kv: kv[0].as_posix()):
                    tar.add(path, arcname=relative.as_posix())
                manifest = BackupManifest(
                    backup_id=backup_id,
                    created_at=datetime.now().isoformat(),
                    data_dir=str(self.data_dir),
                    files=files_info,
                    total_size=total_size,
                    checksum=aggregate_checksum,
                )

                manifest_data = manifest.to_json().encode()
                info = tarfile.TarInfo(name="manifest.json")
                info.size = len(manifest_data)
                tar.addfile(info, io.BytesIO(manifest_data))
            pending.replace(archive_path)

        compressed_size = archive_path.stat().st_size
        ratio = (1 - compressed_size / total_size) * 100 if total_size > 0 else 0

        logger.info(
            "Backup created: %s (%d files, %.1f KB → %.1f KB, %.0f%% compression)",
            archive_path.name,
            len(files_info),
            total_size / 1024,
            compressed_size / 1024,
            ratio,
        )

        return archive_path

    def restore(
        self,
        backup_path: str | Path,
        target_dir: str | Path | None = None,
        *,
        allow_legacy_no_manifest: bool = False,
    ) -> BackupManifest:
        """
        Restore from a backup archive after validating manifest and file integrity.

        Args:
            backup_path: Path to .tar.gz backup
            target_dir: Where to restore (defaults to original data_dir)
            allow_legacy_no_manifest: Opt in to restoring legacy archives lacking manifest.json

        Returns:
            The backup manifest
        """
        backup_path = Path(backup_path)
        restore_dir = (Path(target_dir) if target_dir else self.data_dir).resolve()

        if not backup_path.exists():
            raise FileNotFoundError(f"Backup not found: {backup_path}")

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir).resolve()
            self._safe_extract_tar(backup_path, tmp_root)

            manifest_path = tmp_root / "manifest.json"
            if not manifest_path.exists() and not manifest_path.is_symlink():
                if not allow_legacy_no_manifest:
                    raise ValueError(
                        "Backup integrity verification failed: No manifest found "
                        "(pass allow_legacy_no_manifest=True to restore a legacy archive)"
                    )
                manifest, verified_rel_paths = self._build_legacy_manifest(
                    backup_path, tmp_root, restore_dir
                )
            else:
                manifest, errors, verified_rel_paths = self._validate_extracted_backup(tmp_root)
                if manifest is None or errors:
                    detail = "; ".join(errors) if errors else "Missing or invalid manifest.json"
                    raise ValueError(f"Backup integrity verification failed: {detail}")

            restore_dir.mkdir(parents=True, exist_ok=True)
            # Validate all destination paths before mutating destination directory
            planned_copies: list[tuple[Path, Path]] = []
            for rel_path in verified_rel_paths:
                dest = (restore_dir / rel_path).resolve()
                if not dest.is_relative_to(restore_dir) or dest == restore_dir:
                    raise ValueError(f"Unsafe restore target path: {rel_path}")
                planned_copies.append((tmp_root / rel_path, dest))

            restored = 0
            with tempfile.TemporaryDirectory(dir=restore_dir) as rollback_tmp:
                rollback_root = Path(rollback_tmp)
                saved_originals: list[tuple[Path, Path]] = []
                created_targets: list[Path] = []
                staged_dest: Path | None = None
                try:
                    for src, dest in planned_copies:
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        if dest.exists():
                            rel_dest = dest.relative_to(restore_dir)
                            saved_copy = rollback_root / rel_dest
                            saved_copy.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(str(dest), str(saved_copy))
                            saved_originals.append((saved_copy, dest))
                        else:
                            created_targets.append(dest)

                        if dest.suffix == ".db":
                            for suffix in ("-wal", "-shm"):
                                sidecar = Path(f"{dest}{suffix}")
                                if sidecar.exists():
                                    rel_sidecar = sidecar.relative_to(restore_dir)
                                    saved_sidecar = rollback_root / rel_sidecar
                                    saved_sidecar.parent.mkdir(parents=True, exist_ok=True)
                                    shutil.copy2(str(sidecar), str(saved_sidecar))
                                    saved_originals.append((saved_sidecar, sidecar))
                                    sidecar.unlink()

                        staged_dest = dest.with_name(f".{dest.name}.restore_tmp_{os.getpid()}")
                        shutil.copy2(str(src), str(staged_dest))
                        staged_dest.replace(dest)
                        staged_dest = None
                        restored += 1
                except Exception:
                    if staged_dest is not None and staged_dest.exists():
                        staged_dest.unlink(missing_ok=True)
                    for created in created_targets:
                        if created.exists():
                            created.unlink(missing_ok=True)
                    for saved_copy, dest in saved_originals:
                        if saved_copy.exists():
                            dest.parent.mkdir(parents=True, exist_ok=True)
                            rollback_stage = dest.with_name(
                                f".{dest.name}.rollback_tmp_{os.getpid()}"
                            )
                            shutil.copy2(str(saved_copy), str(rollback_stage))
                            rollback_stage.replace(dest)
                    raise

        logger.info("Restored %d files from %s → %s", restored, backup_path.name, restore_dir)
        return manifest

    def list_backups(self) -> list[dict[str, Any]]:
        """List all available backups."""
        backups = []
        for path in sorted(self.backup_dir.glob("backup_*.tar.gz")):
            try:
                stat = path.stat()
                # Try to read manifest from archive
                manifest = self._read_manifest(path)
                backups.append(
                    {
                        "path": str(path),
                        "name": path.name,
                        "size": stat.st_size,
                        "created": datetime.fromtimestamp(stat.st_mtime).isoformat(),
                        "files": len(manifest.files) if manifest else "?",
                    }
                )
            except Exception:
                backups.append(
                    {
                        "path": str(path),
                        "name": path.name,
                        "size": path.stat().st_size,
                    }
                )
        return backups

    def verify_backup(self, backup_path: str | Path) -> dict[str, Any]:
        """Verify backup integrity by checking manifest, archive member set, and checksums."""
        backup_path = Path(backup_path)
        if not backup_path.exists():
            return {
                "valid": False,
                "error": f"Backup not found: {backup_path}",
                "files_checked": 0,
                "errors": [f"Backup not found: {backup_path}"],
            }

        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_root = Path(tmpdir).resolve()
                self._safe_extract_tar(backup_path, tmp_root)
                manifest, errors, _ = self._validate_extracted_backup(tmp_root)
                if manifest is None:
                    err_msg = errors[0] if errors else "No manifest found"
                    return {
                        "valid": False,
                        "error": err_msg,
                        "files_checked": 0,
                        "errors": errors or [err_msg],
                    }
                return {
                    "valid": len(errors) == 0,
                    "files_checked": len(manifest.files),
                    "errors": errors,
                }
        except (
            tarfile.TarError,
            OSError,
            EOFError,
            ValueError,
            KeyError,
            json.JSONDecodeError,
        ) as exc:
            return {
                "valid": False,
                "error": str(exc),
                "files_checked": 0,
                "errors": [str(exc)],
            }

    def cleanup(self, keep: int = 5) -> int:
        """Remove old backups, keeping the N most recent."""
        if keep < 0:
            raise ValueError(f"keep must be >= 0, got {keep}")
        backups = sorted(self.backup_dir.glob("backup_*.tar.gz"), reverse=True)
        removed = 0
        for path in backups[keep:]:
            path.unlink()
            removed += 1
            logger.info("Removed old backup: %s", path.name)
        return removed

    # ── Cloud Backup ──────────────────────────────────────────────────────

    def configure_cloud(
        self,
        endpoint: str,
        bucket: str,
        access_key: str = "",
        secret_key: str = "",
        region: str = "us-east-1",
    ) -> None:
        """Configure S3-compatible cloud storage."""
        self._cloud_config = {
            "endpoint": endpoint,
            "bucket": bucket,
            "access_key": access_key,
            "secret_key": secret_key,
            "region": region,
        }
        logger.info("Cloud backup configured: %s/%s", endpoint, bucket)

    def push_to_cloud(self, backup_path: str | Path | None = None) -> dict[str, Any]:
        """
        Push a backup to cloud storage.

        Args:
            backup_path: Specific backup to push, or latest if None

        Returns:
            Upload result dict
        """
        if not self._cloud_config:
            return {
                "status": "error",
                "error": "Cloud not configured. Call configure_cloud() first.",
            }

        if backup_path is None:
            backups = sorted(self.backup_dir.glob("backup_*.tar.gz"), reverse=True)
            if not backups:
                return {"status": "error", "error": "No backups found"}
            backup_path = backups[0]
        else:
            backup_path = Path(backup_path)

        try:
            import boto3  # type: ignore
            from botocore.config import Config as BotoConfig  # type: ignore

            s3 = boto3.client(
                "s3",
                endpoint_url=self._cloud_config["endpoint"],
                aws_access_key_id=self._cloud_config["access_key"],
                aws_secret_access_key=self._cloud_config["secret_key"],
                region_name=self._cloud_config["region"],
                config=BotoConfig(signature_version="s3v4"),
            )

            key = f"hbllm-backups/{backup_path.name}"
            s3.upload_file(str(backup_path), self._cloud_config["bucket"], key)

            logger.info(
                "Pushed %s → s3://%s/%s", backup_path.name, self._cloud_config["bucket"], key
            )
            return {
                "status": "success",
                "bucket": self._cloud_config["bucket"],
                "key": key,
                "size": backup_path.stat().st_size,
            }

        except ImportError:
            # Fallback: use httpx for S3-compatible PUT
            return self._push_via_http(backup_path)

    def pull_from_cloud(self, backup_name: str) -> Path:
        """Pull a backup from cloud storage."""
        if not self._cloud_config:
            raise RuntimeError("Cloud not configured")

        safe_name = Path(backup_name).name
        if (
            not backup_name
            or safe_name != backup_name
            or "/" in backup_name
            or "\\" in backup_name
            or ".." in backup_name
        ):
            raise ValueError(f"Invalid backup name for cloud pull: {backup_name!r}")
        local_path = (self.backup_dir / safe_name).resolve()
        if not local_path.is_relative_to(self.backup_dir.resolve()):
            raise ValueError(f"Resolved local path escapes backup directory: {local_path}")

        try:
            import boto3  # type: ignore
            from botocore.config import Config as BotoConfig  # type: ignore

            s3 = boto3.client(
                "s3",
                endpoint_url=self._cloud_config["endpoint"],
                aws_access_key_id=self._cloud_config["access_key"],
                aws_secret_access_key=self._cloud_config["secret_key"],
                region_name=self._cloud_config["region"],
                config=BotoConfig(signature_version="s3v4"),
            )

            key = f"hbllm-backups/{backup_name}"
            s3.download_file(self._cloud_config["bucket"], key, str(local_path))
            logger.info("Pulled %s from cloud", backup_name)

        except ImportError:
            raise RuntimeError("boto3 required for cloud backup. Install with: pip install boto3")

        return local_path

    def _push_via_http(self, backup_path: Path) -> dict[str, Any]:
        """Fallback HTTP upload for environments without boto3."""
        try:
            import httpx  # type: ignore

            endpoint = self._cloud_config["endpoint"]  # type: ignore
            bucket = self._cloud_config["bucket"]  # type: ignore
            key = f"hbllm-backups/{backup_path.name}"

            with open(backup_path, "rb") as f:
                with httpx.Client(timeout=120) as client:
                    resp = client.put(
                        f"{endpoint}/{bucket}/{key}",
                        content=f.read(),
                        headers={"Content-Type": "application/gzip"},
                    )

            return {
                "status": "success" if resp.status_code in (200, 201) else "error",
                "http_status": resp.status_code,
                "key": key,
            }
        except Exception as e:
            return {"status": "error", "error": str(e)}

    # ── Helpers ───────────────────────────────────────────────────────────

    def _collect_backup_files(self) -> list[Path]:
        """Collect all backup-eligible database, tenant, training, and config files."""
        collected: dict[Path, Path] = {}

        def _record(candidate: Path) -> None:
            if not candidate.is_file() or candidate.is_symlink():
                return
            if candidate.name.endswith(_SQLITE_SIDECAR_SUFFIXES):
                return
            rel = candidate.relative_to(self.data_dir)
            collected.setdefault(rel, candidate)

        for pattern in _DB_PATTERNS + _EXTRA_PATTERNS:
            for path in self.data_dir.glob(pattern):
                _record(path)

        training_dir = self.data_dir / "training"
        if training_dir.is_dir():
            for path in training_dir.rglob("*"):
                _record(path)

        tenants_dir = self.data_dir / "tenants"
        if tenants_dir.is_dir():
            for pattern in _DB_PATTERNS + _EXTRA_PATTERNS:
                for path in tenants_dir.glob(f"**/{pattern}"):
                    _record(path)

        return [collected[rel] for rel in sorted(collected.keys(), key=lambda p: p.as_posix())]

    @staticmethod
    def _is_sqlite_file(path: Path) -> bool:
        """Return True when *path* is a SQLite database file based on magic header."""
        if path.suffix != ".db" or not path.is_file():
            return False
        with open(path, "rb") as fh:
            header = fh.read(len(_SQLITE_HEADER))
        return header == _SQLITE_HEADER

    def _build_legacy_manifest(
        self, backup_path: Path, tmp_root: Path, restore_dir: Path
    ) -> tuple[BackupManifest, list[Path]]:
        """Build a manifest for legacy archives explicitly restored without manifest.json."""
        rel_paths = sorted(
            (
                item.relative_to(tmp_root)
                for item in tmp_root.rglob("*")
                if item.is_file() and not item.is_symlink()
            ),
            key=lambda p: p.as_posix(),
        )
        if not rel_paths:
            raise ValueError(
                "Backup integrity verification failed: Legacy archive contains no files"
            )
        files_info = [
            {
                "name": rel.as_posix(),
                "size": (tmp_root / rel).stat().st_size,
                "checksum": self._file_checksum(tmp_root / rel),
            }
            for rel in rel_paths
        ]
        manifest = BackupManifest(
            backup_id=f"legacy_{backup_path.stem}",
            created_at=datetime.now().isoformat(),
            data_dir=str(restore_dir),
            files=files_info,
            total_size=sum(cast(int, item["size"]) for item in files_info),
            checksum=self._aggregate_manifest_checksum(files_info),
        )
        return manifest, rel_paths

    def _file_checksum(self, path: Path) -> str:
        """Calculate SHA256 checksum of a file."""
        sha = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                sha.update(chunk)
        return sha.hexdigest()

    def _checkpoint_databases(self, file_paths: list[Path]) -> None:
        """Run WAL checkpoint on all SQLite databases for consistent backup."""
        for path in file_paths:
            if path.suffix == ".db":
                try:
                    conn = open_connection(str(path))
                    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                    conn.close()
                except Exception as e:
                    logger.debug("[Backup] Not all .db files may be SQLite: %s", e)

    @staticmethod
    def _aggregate_manifest_checksum(files_info: list[dict[str, Any]]) -> str:
        """Compute canonical SHA-256 checksum across all manifest file entries."""
        sha = hashlib.sha256()
        for entry in sorted(files_info, key=lambda item: str(item.get("name", ""))):
            name = str(entry.get("name", ""))
            checksum = str(entry.get("checksum", ""))
            size = int(entry.get("size", 0))
            payload = f"{name}\0{checksum}\0{size}\n".encode()
            sha.update(payload)
        return sha.hexdigest()

    @staticmethod
    def _validate_relative_member_path(name: str, root: Path) -> Path:
        """Validate a member or manifest path stays strictly within root."""
        if not isinstance(name, str) or not name or "\x00" in name:
            raise ValueError(f"Invalid archive member path: {name!r}")
        candidate = Path(name)
        if candidate.is_absolute() or candidate.drive or ".." in candidate.parts:
            raise ValueError(f"Path traversal in archive member: {name!r}")
        resolved = (root / candidate).resolve()
        root_resolved = root.resolve()
        if not resolved.is_relative_to(root_resolved) or resolved == root_resolved:
            raise ValueError(f"Archive member escapes staging root: {name!r}")
        return resolved

    def _safe_extract_tar(self, archive_path: Path, dest_dir: Path) -> None:
        """Safely extract regular files from a gzipped tar archive into dest_dir."""
        dest_resolved = dest_dir.resolve()
        seen_file_paths: set[Path] = set()
        with tarfile.open(archive_path, "r:gz") as tar:
            members = tar.getmembers()
            safe_members: list[tarfile.TarInfo] = []
            for member in members:
                if member.issym() or member.islnk() or member.isdev() or member.isfifo():
                    raise ValueError(f"Disallowed tar member type for '{member.name}'")
                clean_name = member.name
                while clean_name.startswith("./"):
                    clean_name = clean_name[2:]
                if not clean_name or clean_name == ".":
                    continue
                target_path = self._validate_relative_member_path(clean_name, dest_resolved)
                if member.isreg():
                    rel = target_path.relative_to(dest_resolved)
                    if rel in seen_file_paths:
                        raise ValueError(f"Duplicate tar member path for '{member.name}'")
                    seen_file_paths.add(rel)
                    safe_members.append(member)
                elif member.isdir():
                    safe_members.append(member)
                else:
                    raise ValueError(f"Unsupported tar member type for '{member.name}'")
            if hasattr(tarfile, "data_filter"):
                tar.extractall(dest_dir, members=safe_members, filter="data")
            else:
                tar.extractall(dest_dir, members=safe_members)  # nosec B202

    def _validate_extracted_backup(
        self, tmp_root: Path
    ) -> tuple[BackupManifest | None, list[str], list[Path]]:
        """Validate extracted manifest, declared files, checksums, and unexpected members."""
        manifest_path = tmp_root / "manifest.json"
        if not manifest_path.is_file() or manifest_path.is_symlink():
            return None, ["No manifest found"], []

        try:
            with open(manifest_path) as f:
                manifest = BackupManifest.from_dict(json.load(f))
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            return None, [f"Invalid manifest: {exc}"], []

        if not isinstance(manifest.files, list):
            return None, ["Invalid manifest: 'files' must be a list"], []

        errors: list[str] = []
        declared_rel_paths: list[Path] = []
        declared_rel_set: set[Path] = set()

        for file_info in manifest.files:
            if (
                not isinstance(file_info, dict)
                or "name" not in file_info
                or "checksum" not in file_info
            ):
                errors.append("Malformed file entry in manifest")
                continue
            raw_name = str(file_info["name"])
            try:
                file_path = self._validate_relative_member_path(raw_name, tmp_root)
            except ValueError as exc:
                errors.append(str(exc))
                continue
            rel = file_path.relative_to(tmp_root)
            if rel == Path("manifest.json"):
                errors.append("Manifest cannot declare manifest.json as payload")
                continue
            if rel in declared_rel_set:
                errors.append(f"Duplicate manifest entry: {raw_name}")
                continue
            declared_rel_set.add(rel)
            declared_rel_paths.append(rel)

            if not file_path.is_file():
                errors.append(f"Missing: {raw_name}")
                continue
            expected_size = file_info.get("size")
            if expected_size is not None:
                try:
                    expected_int = int(expected_size)
                except (TypeError, ValueError):
                    errors.append(f"Invalid size for manifest entry: {raw_name}")
                    continue
                if file_path.stat().st_size != expected_int:
                    errors.append(f"Size mismatch: {raw_name}")
                    continue
            if self._file_checksum(file_path) != file_info["checksum"]:
                errors.append(f"Checksum mismatch: {raw_name}")

        if manifest.checksum:
            expected_agg = self._aggregate_manifest_checksum(manifest.files)
            if manifest.checksum != expected_agg:
                errors.append("Aggregate manifest checksum mismatch")

        actual_rel_set = {
            item.relative_to(tmp_root)
            for item in tmp_root.rglob("*")
            if item.is_file() and item.relative_to(tmp_root) != Path("manifest.json")
        }
        unexpected = sorted(p.as_posix() for p in (actual_rel_set - declared_rel_set))
        for extra in unexpected:
            errors.append(f"Unexpected archive member: {extra}")

        return manifest, errors, declared_rel_paths

    def _read_manifest(self, archive_path: Path) -> BackupManifest | None:
        """Read manifest from a backup archive."""
        try:
            with tarfile.open(archive_path, "r:gz") as tar:
                member = tar.getmember("manifest.json")
                f = tar.extractfile(member)
                if f:
                    data = json.loads(f.read().decode())
                    return BackupManifest.from_dict(data)
        except (
            KeyError,
            json.JSONDecodeError,
            tarfile.TarError,
            OSError,
            EOFError,
            TypeError,
            ValueError,
        ):
            pass
        return None

    @property
    def stats(self) -> dict[str, Any]:
        """Get backup system statistics."""
        backups = list(self.backup_dir.glob("backup_*.tar.gz"))
        total_size = sum(b.stat().st_size for b in backups)
        db_files = [
            p
            for p in list(self.data_dir.glob("*.db")) + list(self.data_dir.glob("tenants/**/*.db"))
            if p.is_file() and not p.is_symlink() and not p.name.endswith(_SQLITE_SIDECAR_SUFFIXES)
        ]
        db_size = sum(f.stat().st_size for f in db_files)
        return {
            "data_dir": str(self.data_dir),
            "backup_dir": str(self.backup_dir),
            "database_count": len(db_files),
            "database_size_kb": db_size / 1024,
            "backup_count": len(backups),
            "backup_total_size_kb": total_size / 1024,
            "cloud_configured": self._cloud_config is not None,
        }
