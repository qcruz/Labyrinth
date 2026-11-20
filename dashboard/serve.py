#!/usr/bin/env python3
"""Serve the Labyrinth training dashboard.

Usage: python3 dashboard/serve.py [--port 8080]

Serves dashboard/index.html and provides endpoints:
  /data          — training history JSON
  /status        — autotrain process status
  /start         — start auto_train.py
  /stop          — stop auto_train.py
"""

import http.server
import json
import os
import sys
import signal
import subprocess
import argparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DASHBOARD_DIR = os.path.join(ROOT, "dashboard")
HISTORY_PATH = os.path.join(ROOT, "checkpoints", "training_history.json")
AUTOTRAIN_SCRIPT = os.path.join(ROOT, "scripts", "auto_train.py")
AUTOTRAIN_LOG = os.path.join(ROOT, "logs", "auto_train.log")

# Global process handle
_autotrain_proc = None


def _is_running():
    global _autotrain_proc
    if _autotrain_proc is None:
        return False
    poll = _autotrain_proc.poll()
    if poll is not None:
        _autotrain_proc = None
        return False
    return True


def _start_autotrain():
    global _autotrain_proc
    if _is_running():
        return {"ok": False, "error": "Already running", "pid": _autotrain_proc.pid}
    os.makedirs(os.path.dirname(AUTOTRAIN_LOG), exist_ok=True)
    # Trim log if over 1MB
    if os.path.exists(AUTOTRAIN_LOG):
        try:
            sz = os.path.getsize(AUTOTRAIN_LOG)
            if sz > 1_000_000:
                with open(AUTOTRAIN_LOG, "rb") as f:
                    f.seek(-500_000, 2)
                    tail = f.read()
                with open(AUTOTRAIN_LOG, "wb") as f:
                    # Skip partial first line
                    idx = tail.find(b"\n")
                    f.write(tail[idx + 1:] if idx >= 0 else tail)
        except OSError:
            pass
    log_fh = open(AUTOTRAIN_LOG, "a")
    _autotrain_proc = subprocess.Popen(
        [sys.executable, "-u", AUTOTRAIN_SCRIPT],
        cwd=ROOT,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        start_new_session=True,  # own process group so stop doesn't kill serve.py
    )
    return {"ok": True, "pid": _autotrain_proc.pid}


def _stop_autotrain():
    global _autotrain_proc
    if not _is_running():
        return {"ok": True, "msg": "Not running"}
    pid = _autotrain_proc.pid
    # Kill the autotrain wrapper and any child train_incremental processes
    try:
        os.killpg(os.getpgid(pid), signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        _autotrain_proc.terminate()
    try:
        _autotrain_proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            _autotrain_proc.kill()
    _autotrain_proc = None
    return {"ok": True, "pid": pid, "msg": "Stopped"}


def _new_checkpoint():
    """Clear dashboard history and create a fresh checkpoint with preloaded WM."""
    if _is_running():
        return {"ok": False, "error": "Stop training first"}

    # Clear history
    if os.path.exists(HISTORY_PATH):
        with open(HISTORY_PATH, "w") as f:
            f.write("[]")

    # Build fresh checkpoint via subprocess
    # Uses build_wm_enriched() from train_incremental to get the standard WM
    script = os.path.join(ROOT, "scripts", "new_checkpoint.py")
    result = subprocess.run(
        [sys.executable, "-u", script],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    if result.returncode != 0:
        return {"ok": False, "error": result.stderr[-500:] if result.stderr else "Unknown error"}
    return {"ok": True, "msg": "Fresh checkpoint created, history cleared"}


class DashboardHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=DASHBOARD_DIR, **kwargs)

    def do_GET(self):
        if self.path.startswith("/data"):
            self._json_response(self._read_history())
        elif self.path.startswith("/status"):
            self._json_response({"running": _is_running(),
                                 "pid": _autotrain_proc.pid if _autotrain_proc else None})
        elif self.path.startswith("/start"):
            self._json_response(_start_autotrain())
        elif self.path.startswith("/stop"):
            self._json_response(_stop_autotrain())
        elif self.path.startswith("/new-checkpoint"):
            self._json_response(_new_checkpoint())
        elif self.path.startswith("/log"):
            self._json_response(self._read_log())
        else:
            super().do_GET()

    def _read_log(self):
        """Return last 200 lines of the autotrain log."""
        if not os.path.exists(AUTOTRAIN_LOG):
            return {"lines": [], "size": 0}
        try:
            with open(AUTOTRAIN_LOG, "rb") as f:
                f.seek(0, 2)
                size = f.tell()
                # Read last 32KB max
                chunk = min(size, 32768)
                f.seek(-chunk, 2)
                raw = f.read().decode("utf-8", errors="replace")
            lines = raw.split("\n")[-201:]  # last 200 + possible partial first
            if lines and not lines[0]:
                lines = lines[1:]
            return {"lines": lines[-200:], "size": size}
        except Exception as e:
            return {"lines": [f"Error reading log: {e}"], "size": 0}

    def _read_history(self):
        if os.path.exists(HISTORY_PATH):
            with open(HISTORY_PATH) as f:
                return f.read()
        return "[]"

    def _json_response(self, data):
        try:
            body = data if isinstance(data, str) else json.dumps(data)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(body.encode())
        except Exception as e:
            self.send_response(500)
            self.end_headers()
            self.wfile.write(json.dumps({"error": str(e)}).encode())

    def log_message(self, format, *args):
        pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    # Adopt any existing auto_train.py process
    global _autotrain_proc
    import shutil
    result = subprocess.run(["pgrep", "-f", "auto_train.py"], capture_output=True, text=True)
    if result.stdout.strip():
        pids = result.stdout.strip().split("\n")
        print(f"Found existing auto_train.py (PID {pids[0]}) — will track it")

    server = http.server.HTTPServer(("", args.port), DashboardHandler)
    print(f"Dashboard: http://localhost:{args.port}")
    print(f"  /start — start autotrain")
    print(f"  /stop  — stop autotrain")
    print(f"Press Ctrl+C to stop dashboard")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        if _is_running():
            print("\nStopping autotrain...")
            _stop_autotrain()
        print("Done.")


if __name__ == "__main__":
    main()
