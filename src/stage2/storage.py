"""Проверка свободного места и записи перед длительным запуском."""
import os
from pathlib import Path
import shutil
import tempfile


MIN_FREE_BYTES = 2 * 1024 ** 3


def check_storage(directory, minimum_free_bytes=MIN_FREE_BYTES):
    directory = Path(directory)
    if not directory.is_dir():
        raise RuntimeError(f"Output directory is unavailable: {directory}. Mount the original Google Drive first.")
    usage = shutil.disk_usage(directory)
    if usage.free < minimum_free_bytes:
        raise RuntimeError(
            f"Insufficient output storage at {directory}: {usage.free / 2**30:.2f} GiB free; "
            f"at least {minimum_free_bytes / 2**30:.2f} GiB required. "
            "Free space before training or generation. Keep downloaded model caches on the local Colab disk."
        )
    probe = None
    try:
        payload = os.urandom(4096)
        with tempfile.NamedTemporaryFile(prefix=".storage-check-", dir=directory, delete=False) as stream:
            probe = Path(stream.name)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        if probe.read_bytes() != payload:
            raise OSError("Storage probe readback differs")
    except OSError as error:
        raise RuntimeError(f"Output storage write check failed at {directory}: {error}") from error
    finally:
        if probe is not None:
            probe.unlink(missing_ok=True)
    print(f"Output storage: {usage.free / 2**30:.2f} GiB free; write/read check passed", flush=True)
    return usage
