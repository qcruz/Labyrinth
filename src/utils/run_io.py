"""Local run persistence. Keep the previous file visible until a write completes."""
from contextlib import contextmanager
import errno
import fcntl
import shutil
import json
import time
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


GIB = 1 << 30


class LowCheckpointSpace(RuntimeError):
    """Insufficient space to safely stage the next checkpoint."""


def check_space(directory, staging_bytes, *, reserve=2 * GIB):
    free = shutil.disk_usage(directory).free
    required = reserve + staging_bytes
    if free < required:
        raise LowCheckpointSpace(
            f"Checkpoint storage low in {directory}. Free {free/GIB:.2f} GiB, "
            f"need {required/GIB:.2f} GiB including reserve. "
            "Free disk space before retrying. The last completed checkpoint is preserved."
        )


def model_budget(path):
    try:
        size = Path(path).stat().st_size
    except FileNotFoundError:
        size = 0
    return max(GIB // 2, 2 * size)


def check_model_space(path):
    """Manual initialization still requires room for a safe replacement."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    check_space(path.parent, model_budget(path))


def training_storage(path):
    path = Path(path)
    free = shutil.disk_usage(path.parent).free
    threshold = 3 * GIB + model_budget(path)
    return dict(free_gib=round(free / GIB, 2), warning_gib=round(threshold / GIB, 2),
                low=free < threshold)


def warn_training_space(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    status = training_storage(path)
    if status["low"]:
        print(f"WARNING low disk space. {status['free_gib']:.2f} GiB free, "
              f"advisory level {status['warning_gib']:.2f} GiB. Continuing training.", flush=True)


def disk_full(exc):
    # PyTorch may wrap the original OSError while closing its ZIP writer.
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, OSError) and exc.errno in (errno.ENOSPC, errno.EDQUOT):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def retry_write(write):
    while True:
        try:
            return write()
        except Exception as exc:
            if not disk_full(exc):
                raise
        print("WARNING disk full. Keeping state in memory and retrying write in 60s.", flush=True)
        time.sleep(60)


@contextmanager
def atomic_output(path, mode="w"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(mode=mode, dir=path.parent, delete=False)
    try:
        with stream:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(stream.name, path)
    finally:
        Path(stream.name).unlink(missing_ok=True)


@contextmanager
def exclusive_run(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Another process is using {path.name}") from None
        yield

def read_json_retry(path):
    """Reopen on transient filesystem timeouts. Never mask malformed data."""
    for attempt in range(3):
        try:
            with open(path, encoding="utf-8") as stream:
                return json.load(stream)
        except TimeoutError:
            if attempt == 2:
                raise
            print(f"Read timeout on {path}, retrying ({attempt+1}/2)", flush=True)
            time.sleep(2 ** attempt)
