"""Private, quota-limited artifacts for live sandbox sessions."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import tempfile
import time
import uuid

from .python_runner import run_python

ROOT = Path.home() / "Library/Application Support/Labyrinth/FileStore"
CREATE = "amber orbit ledger 47 "
RUN = "silver comet execute 83"
MAX_FILES, MAX_BYTES, TTL = 32, 128 * 1024, 7 * 86400
DELAYS = {"create": 600, "run": 3600}
NAME = re.compile(r"[0-9a-f]{32}\.(txt|md|json|csv|py)")


def parse(draft):
    if not draft.startswith(CREATE):
        return None
    ext, _, body = draft[len(CREATE):].partition(" ")
    if ext not in ("txt", "md", "json", "csv", "py") or not body.strip():
        return None
    if len(body.encode()) > 4096 or "\0" in body:
        return None
    if ext == "py" and (len(body.encode()) > 1024 or len(body.splitlines()) > 32):
        return None
    return ext, body


def private_directory(path):
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    meta = path.lstat()
    if (not stat.S_ISDIR(meta.st_mode) or meta.st_uid != os.getuid()
            or meta.st_mode & 0o077):
        raise ValueError("unsafe directory")


def read_owned(path, limit):
    meta = path.lstat()
    if (not stat.S_ISREG(meta.st_mode) or meta.st_nlink != 1 or meta.st_size > limit
            or meta.st_uid != os.getuid() or meta.st_mode & 0o077):
        raise ValueError("unexpected file")
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as stream:
        if not os.path.samestat(meta, os.fstat(stream.fileno())):
            raise ValueError("changed file")
        data = stream.read(limit + 1)
    if len(data) != meta.st_size:
        raise ValueError("changed size")
    return data, meta.st_ino


class SandboxFiles:
    def __init__(self, root=ROOT):
        self.root = Path(root)
        self.folder = self.root / "SandboxFiles"
        self.reset()

    def reset(self):
        self.created = None
        self.used = False
        return self.action("cleanup", "")

    def eligible(self, action, draft):
        if action == "create":
            return self.created is None and parse(draft) is not None
        return (action == "run" and not self.used and draft == RUN
                and self.created is not None and self.created.endswith(".py"))

    def action(self, action, draft):
        if action != "cleanup" and not self.eligible(action, draft):
            return "denied", ""
        try:
            private_directory(self.root)
            fd = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                status, result = self._locked(action, draft)
            finally:
                os.close(fd)
        except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError):
            return "unavailable", ""
        # The run reservation is durable before any evaluation starts.
        return run_python(result) if status == "reserved" else (status, result)

    def _locked(self, action, draft):
        manifest = self.root / "state.json"
        if manifest.exists():
            state = json.loads(read_owned(manifest, 32768)[0])
        elif self.folder.exists() or manifest.is_symlink():
            raise ValueError("missing manifest")
        else:
            state = dict(files={}, create=0, run=0)
        private_directory(self.folder)
        now = time.time()
        files = state["files"]
        if any(not 0 <= state[key] <= now for key in DELAYS):
            raise ValueError("clock or state")
        if len(files) > MAX_FILES or set(os.listdir(self.folder)) != set(files):
            raise ValueError("unexpected inventory")
        contents = {}
        for name, record in files.items():
            if not NAME.fullmatch(name):
                raise ValueError("invalid name")
            data, inode = read_owned(self.folder / name, 4096)
            if record["inode"] != inode or record["hash"] != hashlib.sha256(data).hexdigest():
                raise ValueError("changed artifact")
            contents[name] = data
        for name in list(files):
            if now - files[name]["created"] >= TTL:
                (self.folder / name).unlink()
                del files[name], contents[name]
        status, result = "clean", ""
        if action != "cleanup":
            if now - state[action] < DELAYS[action]:
                status = "cooldown"
            elif action == "create":
                ext, body = parse(draft)
                data = body.encode()
                if len(files) >= MAX_FILES or sum(map(len, contents.values())) + len(data) > MAX_BYTES:
                    status = "full"
                else:
                    name = uuid.uuid4().hex + "." + ext
                    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
                    with os.fdopen(os.open(self.folder / name, flags, 0o600), "wb") as f:
                        f.write(data)
                        f.flush()
                        os.fsync(f.fileno())
                        inode = os.fstat(f.fileno()).st_ino
                    files[name] = dict(created=now, inode=inode, hash=hashlib.sha256(data).hexdigest())
                    state[action] = now
                    status, result = "created", name
            elif self.created in contents:
                state[action] = now
                status, result = "reserved", contents[self.created].decode()
            else:
                status = "missing"
        with tempfile.NamedTemporaryFile(dir=self.root, mode="w", delete=False) as f:
            json.dump(state, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(f.name, manifest)
        if status == "created":
            self.created = result
        elif status == "reserved":
            self.used = True
        return status, result
