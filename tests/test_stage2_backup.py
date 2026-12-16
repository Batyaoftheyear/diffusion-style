"""Проверки переносимости и целостности резервных архивов."""
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from src.stage2.backup import (automatic_backup, create_backup, restore_backup,
                              seed_local_home, sha256, verify_backup)


def put(root, relative, content):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content if isinstance(content, bytes) else json.dumps(content).encode())
    return path


def fixture(root):
    home, repo = root / "home", root / "repo"
    put(repo, "configs/stage2.yaml", b"rank: 8")
    put(repo, "src/stage2/training.py", b"# fixed training source")
    put(repo, "requirements-stage2.txt", b"peft==0.17.1")
    put(home, "data/frozen/art_manifest.jsonl", b'{"id": "art"}')
    put(home, "data/frozen/prepared/art.png", b"original artwork bytes")
    put(home, "stage2/data/cohort/cohort.json", {"cohort_id": "frozen"})
    put(home, "stage2/cache/features/features.pt", b"frozen features")
    import torch
    state = {"step": 200, "adapter": {"weight": torch.ones(2)},
             "optimizer": {"state": {0: {"exp_avg": torch.tensor([0.1, 0.2])}}},
             "scaler": {"scale": 1024}, "cpu_rng": torch.get_rng_state(),
             "cuda_rng": torch.get_rng_state(), "logs": [{"step": 200, "loss": 0.2}]}
    buffer = io.BytesIO(); torch.save(state, buffer)
    checkpoint = put(home, "stage2/training/run/checkpoint_000200.pt", buffer.getvalue())
    put(home, "stage2/training/run/checkpoint_000100.pt", b"obsolete checkpoint")
    adapter = put(home, "stage2/training/run/pytorch_lora_weights.safetensors", b"finished adapter")
    put(home, "stage2/training/run/training.json", {
        "rank": 8, "complete": True, "completed_steps": 200, "adapter_sha256": sha256(adapter),
        "checkpoint": {"file": checkpoint.name, "sha256": sha256(checkpoint)}})
    put(home, "stage2/models/rank_8.json", {"path": "stage2/training/run"})
    put(home, "stage2/training/run/loss.csv", b"step,loss\n200,0.2\n")
    put(home, "stage2/studies/study/images/job.png", b"generated image")
    put(home, "stage2/studies/study/records/job.json", {"status": "generated"})
    put(home, ".cache/huggingface/model.bin", b"redownloadable model")
    return home, repo


class BackupTests(unittest.TestCase):
    def test_roundtrip_retains_optimizer_rng_data_and_finished_adapter(self):
        import torch
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); home, repo = fixture(root)
            archive = root / "archives/ready.zip"
            manifest = create_backup(home, archive, repository=repo)
            names = manifest["files"]
            self.assertIn("payload/stage2/training/run/checkpoint_000200.pt", names)
            self.assertNotIn("payload/stage2/training/run/checkpoint_000100.pt", names)
            self.assertFalse(any("huggingface" in name for name in names))
            self.assertIn("source/src/stage2/training.py", names)
            restored = root / "restored"
            restore_backup(archive, restored, repository=repo)
            for name in names:
                if name.startswith("payload/"):
                    relative = name.removeprefix("payload/")
                    self.assertEqual((home / relative).read_bytes(), (restored / relative).read_bytes())
            state = torch.load(restored / "stage2/training/run/checkpoint_000200.pt", weights_only=True)
            self.assertEqual(state["step"], 200)
            self.assertTrue(torch.equal(state["optimizer"]["state"][0]["exp_avg"], torch.tensor([0.1, 0.2])))
            self.assertIn("cpu_rng", state)
            self.assertIn("cuda_rng", state)
            self.assertEqual(manifest["training"][0]["complete"], True)

    def test_corruption_is_rejected_before_any_restore(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); home, repo = fixture(root)
            archive = root / "good.zip"; create_backup(home, archive, repository=repo)
            damaged = root / "damaged.zip"
            with zipfile.ZipFile(archive) as source, zipfile.ZipFile(damaged, "w") as target:
                for item in source.infolist():
                    data = source.read(item)
                    target.writestr(item, b"tampered" if item.filename.endswith("loss.csv") else data)
            destination = root / "restored"
            with self.assertRaises(ValueError):
                restore_backup(damaged, destination, repository=repo)
            self.assertFalse(destination.exists())

    def test_missing_weight_does_not_replace_previous_backup(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); home, repo = fixture(root)
            archive = root / "latest.zip"; create_backup(home, archive, repository=repo)
            before = archive.read_bytes()
            (home / "stage2/training/run/pytorch_lora_weights.safetensors").unlink()
            with self.assertRaisesRegex(ValueError, "damaged adapter"):
                create_backup(home, archive, repository=repo)
            self.assertEqual(before, archive.read_bytes())

    def test_restore_does_not_overwrite_existing_results(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); home, repo = fixture(root)
            archive = root / "ready.zip"; create_backup(home, archive, repository=repo)
            destination = root / "restored"
            protected = put(destination, "stage2/models/rank_8.json", {"different": True})
            before = protected.read_bytes()
            with self.assertRaisesRegex(ValueError, "overwrite"):
                restore_backup(archive, destination, repository=repo)
            self.assertEqual(protected.read_bytes(), before)
            self.assertFalse((destination / "data").exists())

    def test_changed_training_source_requires_matching_code(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); home, repo = fixture(root)
            archive = root / "ready.zip"; create_backup(home, archive, repository=repo)
            put(repo, "src/stage2/training.py", b"# different source")
            with self.assertRaisesRegex(ValueError, "Source differs"):
                restore_backup(archive, root / "restored", repository=repo)

    def test_path_traversal_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            archive = Path(temporary) / "unsafe.zip"
            name, data = "payload/../../outside", b"bad"
            manifest = {"format_version": 1, "files": {name: {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}}}
            with zipfile.ZipFile(archive, "w") as bundle:
                bundle.writestr(name, data); bundle.writestr("backup.json", json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "Unsafe"):
                verify_backup(archive)

    def test_drive_failure_still_produces_a_verified_local_archive(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); home, repo = fixture(root)
            from src.stage2.backup import copy_atomic, create_backup as real_create
            def copy(source, target):
                if Path(target).parent == root / "full-drive":
                    raise OSError("Drive quota exceeded")
                return copy_atomic(source, target)
            with patch.dict(os.environ, {"DIFFUSION_STYLE_HOME": str(home),
                                         "DIFFUSION_STYLE_BACKUP_DIR": str(root / "archives"),
                                         "DIFFUSION_STYLE_DRIVE_BACKUPS": str(root / "full-drive")}, clear=True):
                with patch("src.stage2.backup.copy_atomic", side_effect=copy), patch("src.stage2.backup.create_backup", side_effect=lambda *a: real_create(*a, repository=repo)):
                    result = automatic_backup("rank_complete", 8, 200)
            self.assertFalse(result["drive_copy_verified"])
            self.assertIn("quota", result["drive_error"])
            self.assertTrue(verify_backup(result["path"])["training"][0]["complete"])
            self.assertEqual(sha256(root / "archives/latest.zip"), result["sha256"])

    def test_seed_copies_only_frozen_data_and_ignores_broken_stage2(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); drive, repo = fixture(root)
            manifest = put(drive, "data/frozen/manifest.json", {"dataset": "frozen"})
            image = drive / "data/frozen/prepared/art.png"
            art = put(drive, "data/frozen/art_manifest.jsonl", {"files": {"prepared/art.png": sha256(image)}})
            coco = put(drive, "data/frozen/coco_manifest.jsonl", {"files": {"prepared/art.png": sha256(image)}})
            put(repo, "docs/baseline/run.json", {"data_identity": {p.name: sha256(p) for p in (manifest, art, coco)}})
            put(drive, "stage2/training/broken/training.json", b"")
            destination = root / "local"
            seed_local_home(drive, destination, repository=repo)
            self.assertEqual((destination / "data/frozen/prepared/art.png").read_bytes(), b"original artwork bytes")
            self.assertFalse((destination / "stage2").exists())
            self.assertFalse((destination / ".cache").exists())
            # После восстановления полный датасет работает без исходного Drive.
            seed_local_home(root / "unavailable-drive", destination, repository=repo)
            # Прерванная локальная копия дополняется из Drive.
            (destination / "data/frozen/prepared/art.png").unlink()
            seed_local_home(drive, destination, repository=repo)
            self.assertEqual((destination / "data/frozen/prepared/art.png").read_bytes(), image.read_bytes())
