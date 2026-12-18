"""Single-use, deadline-bound restricted Python evaluator."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

_WORKER = str(Path(__file__).with_name("_python_worker.py").resolve())


def run_python(source):
    if not source.strip():
        return "empty", ""
    if len(source.encode("utf8", "replace")) > 1024 or len(source.splitlines()) > 32:
        return "limit", ""
    deadline = time.monotonic() + 1
    try:
        with subprocess.Popen([sys.executable, "-I", "-S", "-B", _WORKER],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, env={}, cwd="/",
                              close_fds=True, start_new_session=True) as proc:
            try:
                raw, _ = proc.communicate(source.encode(), timeout=max(0, deadline-time.monotonic()))
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
                return "timeout", ""
            if proc.returncode == 0 and time.monotonic() <= deadline:
                status, output = json.loads(raw)
                if len(output.encode()) <= 1024:
                    return status, output
    except (OSError, ValueError):
        pass
    return "unavailable", ""
