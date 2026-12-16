"""Проверки отказа при заполненном или недоступном хранилище."""
import errno
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src.stage2.storage import check_storage, MIN_FREE_BYTES


class StorageTests(unittest.TestCase):
    def test_full_storage_stops_before_writing(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch("src.stage2.storage.shutil.disk_usage", return_value=SimpleNamespace(free=0)):
                with patch("src.stage2.storage.tempfile.NamedTemporaryFile") as create:
                    with self.assertRaisesRegex(RuntimeError, "Insufficient output storage"):
                        check_storage(directory)
                    create.assert_not_called()
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_failed_flush_stops_and_removes_probe(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch("src.stage2.storage.shutil.disk_usage", return_value=SimpleNamespace(free=MIN_FREE_BYTES)):
                with patch("src.stage2.storage.os.fsync", side_effect=OSError(errno.ENOSPC, "No space left")):
                    with self.assertRaisesRegex(RuntimeError, "write check failed"):
                        check_storage(directory)
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_success_checks_readback_and_preserves_existing_files(self):
        with tempfile.TemporaryDirectory() as directory:
            existing = Path(directory) / "weights.safetensors"
            existing.write_bytes(b"existing")
            with patch("src.stage2.storage.shutil.disk_usage", return_value=SimpleNamespace(free=MIN_FREE_BYTES)):
                result = check_storage(directory)
            self.assertEqual(result.free, MIN_FREE_BYTES)
            self.assertEqual(list(Path(directory).iterdir()), [existing])
            self.assertEqual(existing.read_bytes(), b"existing")

    def test_missing_mount_is_not_created(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing-drive"
            with self.assertRaisesRegex(RuntimeError, "Mount the original Google Drive"):
                check_storage(missing)
            self.assertFalse(missing.exists())
