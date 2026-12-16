"""Локальные резервные архивы данных, обучения и результатов."""
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
import tempfile
from datetime import datetime, timezone
import zipfile

REPOSITORY = Path(__file__).resolve().parents[2]
FORMAT_VERSION = 1
MAX_UNPACKED_BYTES = 20 * 1024 ** 3


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def checked_path(root, relative):
    name = PurePosixPath(relative)
    if not relative or name.as_posix() != relative or name.is_absolute() or ".." in name.parts or "\\" in relative or ":" in relative:
        raise ValueError(f"Unsafe backup path: {relative}")
    path = Path(root).joinpath(*name.parts)
    if not path.resolve().is_relative_to(Path(root).resolve()):
        raise ValueError(f"Backup path escapes destination: {relative}")
    return path


def copy_atomic(source, target):
    source, target = Path(source), Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(prefix=".backup-", suffix=".part", dir=target.parent, delete=False) as out:
            temporary = Path(out.name)
            with source.open("rb") as stream:
                shutil.copyfileobj(stream, out, length=1024 * 1024)
            out.flush()
            os.fsync(out.fileno())
        if sha256(temporary) != sha256(source):
            raise OSError("Backup copy checksum differs")
        os.replace(temporary, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def dataset_complete(folder, expected):
    try:
        if not all((folder / name).is_file() and sha256(folder / name) == value for name, value in expected.items()):
            return False
        for name in ("art_manifest.jsonl", "coco_manifest.jsonl"):
            for line in (folder / name).read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                for relative, digest in json.loads(line)["files"].items():
                    path = checked_path(folder, relative)
                    if not path.is_file() or sha256(path) != digest:
                        return False
        return True
    except (OSError, ValueError, KeyError):
        return False


def seed_local_home(drive_home, local_home, repository=REPOSITORY):
    """Копирует только закреплённый датасет первого этапа; результаты не перезаписывает."""
    drive_home, local_home = Path(drive_home), Path(local_home)
    if drive_home.resolve() == local_home.resolve() or local_home.resolve().is_relative_to(drive_home.resolve()):
        raise ValueError("The working directory must be outside Google Drive")
    expected = read_json(Path(repository) / "docs/baseline/run.json")["data_identity"]
    local_candidates = [p.parent for p in (local_home / "data").glob("*/manifest.json") if dataset_complete(p.parent, expected)]
    if len(local_candidates) == 1:
        print(f"Reusing verified local dataset: {local_home}", flush=True)
        return local_home
    candidates = [p.parent for p in (drive_home / "data").glob("*/manifest.json")
                  if all((p.parent / name).is_file() and sha256(p.parent / name) == value for name, value in expected.items())]
    if len(candidates) != 1:
        raise ValueError("The original stage 1 dataset was not found on Drive")
    source = candidates[0]
    for path in sorted(source.rglob("*")):
        if not path.is_file() or path.name.endswith((".tmp", ".part")):
            continue
        if path.is_symlink() or path.stat().st_size == 0:
            raise ValueError(f"Invalid dataset file: {path}")
        target = local_home / path.relative_to(drive_home)
        if target.exists():
            if sha256(target) != sha256(path):
                raise ValueError(f"Local dataset differs: {target}")
        else:
            copy_atomic(path, target)
    if not dataset_complete(local_home / source.relative_to(drive_home), expected):
        raise ValueError("Local dataset verification failed after copying")
    print(f"Local dataset ready: {local_home}", flush=True)
    return local_home


def payload_files(home):
    home = Path(home)
    omitted = set()
    training = []
    for meta in sorted((home / "stage2/training").glob("*/training.json")):
        info = read_json(meta)
        checkpoint = info.get("checkpoint")
        if checkpoint:
            path = checked_path(meta.parent, checkpoint["file"])
            if not path.is_file() or sha256(path) != checkpoint["sha256"]:
                raise ValueError(f"Cannot back up a damaged checkpoint: {path}")
            omitted.update(p for p in meta.parent.glob("checkpoint_*.pt") if p != path)
        if info.get("complete"):
            adapter = meta.parent / "pytorch_lora_weights.safetensors"
            if not adapter.is_file() or sha256(adapter) != info["adapter_sha256"]:
                raise ValueError(f"Cannot back up a damaged adapter: {adapter}")
        training.append({"path": meta.parent.relative_to(home).as_posix(), "rank": info["rank"],
                         "complete": info.get("complete", False), "smoke": info.get("smoke", False),
                         "completed_steps": info.get("completed_steps", 0)})
    result = {}
    for directory in (home / "data", home / "stage2"):
        for path in sorted(directory.rglob("*")):
            if not path.is_file() or path in omitted or path.name.endswith((".tmp", ".part")) or "__pycache__" in path.parts:
                continue
            if path.is_symlink() or path.stat().st_size == 0:
                raise ValueError(f"Cannot back up an empty or linked artifact: {path}")
            result["payload/" + path.relative_to(home).as_posix()] = path
    if not result:
        raise ValueError("No data or stage 2 artifacts to back up")
    return result, training


def source_files(repository):
    repository = Path(repository)
    paths = []
    for directory in ("src", "scripts", "configs"):
        paths.extend(p for p in (repository / directory).rglob("*")
                     if p.is_file() and "__pycache__" not in p.parts and p.suffix in (".py", ".yaml", ".json"))
    paths.extend(repository / name for name in ("requirements.txt", "requirements-stage2.txt", "docs/baseline/run.json")
                 if (repository / name).is_file())
    return {"source/" + path.relative_to(repository).as_posix(): path for path in sorted(paths)}


def verify_backup(archive):
    with zipfile.ZipFile(archive) as bundle:
        names = bundle.namelist()
        if len(names) != len(set(names)) or "backup.json" not in names:
            raise ValueError("Invalid or duplicate backup members")
        if bundle.getinfo("backup.json").file_size > 10 * 1024 ** 2:
            raise ValueError("Backup manifest is too large")
        manifest = json.loads(bundle.read("backup.json"))
        if manifest.get("format_version") != FORMAT_VERSION:
            raise ValueError("Unsupported backup format")
        members = manifest["files"]
        if set(names) != set(members) | {"backup.json"}:
            raise ValueError("Backup member list differs from the manifest")
        if sum(item.file_size for item in bundle.infolist()) > MAX_UNPACKED_BYTES:
            raise ValueError("Backup exceeds the extraction limit")
        for name, expected in members.items():
            checked_path(Path(tempfile.gettempdir()) / "backup-path-check", name)
            if not name.startswith(("payload/data/", "payload/stage2/", "source/")):
                raise ValueError(f"Unexpected backup member: {name}")
            item = bundle.getinfo(name)
            if stat.S_ISLNK(item.external_attr >> 16) or item.is_dir() or item.file_size != expected["bytes"] or item.file_size == 0:
                raise ValueError(f"Invalid backup member: {name}")
            digest = hashlib.sha256()
            with bundle.open(item) as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            if digest.hexdigest() != expected["sha256"]:
                raise ValueError(f"Backup checksum differs: {name}")
        return manifest


def create_backup(home, archive, event="manual", repository=REPOSITORY):
    home, archive = Path(home), Path(archive)
    if archive.resolve().is_relative_to(home.resolve()):
        raise ValueError("Place backups outside the working directory")
    paths, training = payload_files(home)
    sources = source_files(repository)
    if any(path.is_symlink() for path in sources.values()):
        raise ValueError("Source snapshot cannot include symbolic links")
    paths.update(sources)
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repository, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    manifest = {"format_version": FORMAT_VERSION, "created_utc": datetime.now(timezone.utc).isoformat(),
                "event": event, "git_commit": commit, "training": training,
                "files": {name: {"bytes": path.stat().st_size, "sha256": sha256(path)} for name, path in paths.items()}}
    archive.parent.mkdir(parents=True, exist_ok=True)
    pending = archive.with_suffix(".zip.part")
    try:
        with zipfile.ZipFile(pending, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True) as bundle:
            for name, path in paths.items():
                bundle.write(path, name)
            bundle.writestr("backup.json", json.dumps(manifest, ensure_ascii=False, indent=2))
        verify_backup(pending)
        with pending.open("r+b") as stream:
            os.fsync(stream.fileno())
        os.replace(pending, archive)
    finally:
        pending.unlink(missing_ok=True)
    return manifest


def restore_backup(archive, home, repository=REPOSITORY):
    """Проверяет весь архив до записи; существующие отличающиеся файлы сохраняет."""
    home, repository = Path(home), Path(repository)
    manifest = verify_backup(archive)
    # Эти модули определяют совместимость обучения и генерации.
    for relative in ("src/stage2/training.py", "src/stage2/generation.py", "src/stage2/plan.py", "src/stage2/schedules.py"):
        entry = manifest["files"].get("source/" + relative)
        if entry and (not (repository / relative).is_file() or sha256(repository / relative) != entry["sha256"]):
            raise ValueError(f"Source differs: {relative}. Restore source/ from the archive or checkout commit {manifest['git_commit']} first.")
    selected = {name: value for name, value in manifest["files"].items() if name.startswith("payload/")}
    for name, value in selected.items():
        path = checked_path(home, name.removeprefix("payload/"))
        if path.exists() and (not path.is_file() or sha256(path) != value["sha256"]):
            raise ValueError(f"Restore would overwrite an existing artifact: {path}. Choose an empty working directory.")
    home.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as bundle:
        for name in selected:
            target = checked_path(home, name.removeprefix("payload/"))
            if target.exists():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stream:
                pending = Path(stream.name)
                try:
                    with bundle.open(name) as source:
                        shutil.copyfileobj(source, stream, length=1024 * 1024)
                    stream.flush()
                    os.fsync(stream.fileno())
                except BaseException:
                    stream.close()
                    pending.unlink(missing_ok=True)
                    raise
            try:
                os.replace(pending, target)
            finally:
                pending.unlink(missing_ok=True)
    print(f"Restored verified backup: {home}", flush=True)
    return manifest


def automatic_backup(event, rank=None, step=None):
    directory = os.environ.get("DIFFUSION_STYLE_BACKUP_DIR")
    if not directory:
        return None
    home = Path(os.environ["DIFFUSION_STYLE_HOME"])
    directory = Path(directory)
    suffix = f"rank{rank}_step{step}" if rank is not None else datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    archive = directory / f"{event}_{suffix}.zip"
    create_backup(home, archive, event)
    copy_atomic(archive, directory / "latest.zip")
    drive = os.environ.get("DIFFUSION_STYLE_DRIVE_BACKUPS")
    saved, error = False, None
    if drive:
        if Path(drive).resolve().is_relative_to(home.resolve()) or Path(drive).resolve() == directory.resolve():
            raise ValueError("Drive backups must be outside the working and local backup directories")
        try:
            copy_atomic(archive, Path(drive) / "latest.zip")
            saved = True
        except OSError as failure:
            error = str(failure)
            print(f"Drive backup failed; the verified LOCAL archive is available for download: {archive}: {failure}", flush=True)
    result = {"path": str(archive), "event": event, "rank": rank, "step": step,
              "bytes": archive.stat().st_size, "sha256": sha256(archive), "drive_copy_verified": saved, "drive_error": error}
    print("BACKUP_READY " + json.dumps(result), flush=True)
    return result
