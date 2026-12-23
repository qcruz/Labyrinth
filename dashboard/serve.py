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
import threading
import uuid
import json
import os
import sys
import signal
import subprocess
import argparse
from pathlib import Path
if __package__:
    from . import experience
else:
    import experience

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DASHBOARD_DIR = os.path.join(ROOT, "dashboard")
HISTORY_PATH = os.path.join(ROOT, "checkpoints", "training_history.json")
AUTOTRAIN_SCRIPT = os.path.join(ROOT, "scripts", "auto_train.py")
AUTOTRAIN_LOG = os.path.join(ROOT, "logs", "auto_train.log")
SANDBOX_SCRIPT = os.path.join(ROOT, "scripts", "run_sandbox_dashboard.py")
SANDBOX_LOG = os.path.join(ROOT, "logs", "sandbox_live.jsonl")

# Global process handles
_autotrain_proc = None
_sandbox_proc = None


def _find_checkpoint():
    """Find the active checkpoint file."""
    for name in ["incremental_v44_rewhead.pt", "incremental_v43_ctx_only.pt", "leading_model.pt"]:
        p = os.path.join(ROOT, "checkpoints", name)
        if os.path.exists(p):
            return p
    return None


_feed_proc = None


def _feeding():
    return _feed_proc is not None and _feed_proc.poll() is None


def _feed_status():
    running = _feeding()
    if _feed_proc is None:
        return {"running": False}
    try:
        data = json.loads((Path(ROOT) / "logs/world_feed.json").read_text())
    except (OSError, ValueError):
        data = {}
    if not running and "ok" not in data:
        data["error"] = "Feed interrupted. Check logs/world_feed.log"
    return dict(data, running=running)


def _start_feed(sources):
    if _checkpoint_job.get("running"):
        raise ValueError("Wait for checkpoint creation to finish")
    global _feed_proc
    if _feeding() or _is_running():
        raise ValueError("Wait for the current feed or stop training first")
    if (not isinstance(sources, list) or not sources or len(sources) > 11
            or any(not isinstance(x, str) or not x.replace("_", "").isalpha() for x in sources)
            or set(sources) == {"web_archive"}):
        raise ValueError("Select a teaching source")
    folder = Path(ROOT) / "logs"
    folder.mkdir(exist_ok=True)
    (folder / "world_feed.json").unlink(missing_ok=True)
    with (folder / "world_feed.log").open("w") as stream:
        _feed_proc = subprocess.Popen(
            [sys.executable, "-u", "-m", "scripts.feed_world_model", *sources],
            cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
    return {"running": True}


def _is_running():
    global _autotrain_proc
    if _autotrain_proc is not None:
        if _autotrain_proc.poll() is None:
            return True
        _autotrain_proc = None
    # An auto-trainer can outlive the applet or be started from a terminal.
    import fcntl
    try:
        with open(os.path.join(ROOT, "checkpoints", ".auto_train.lock"), "rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except FileNotFoundError:
        return False
    except BlockingIOError:
        return True
    return False


def _stop_request():
    return os.path.join(ROOT, "checkpoints", ".stop_after_cycle")


def _start_autotrain(max_epoch=0, only=""):
    if _checkpoint_job.get("running"):
        return {"ok": False, "error": "Wait for checkpoint creation to finish"}
    global _autotrain_proc
    if _feeding():
        return {"ok": False, "error": "Wait for Feed World Model to finish"}
    if _is_running():
        return {"ok": False, "error": "Already running", "pid": _autotrain_proc.pid if _autotrain_proc else None}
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
    cmd = [sys.executable, "-u", AUTOTRAIN_SCRIPT]
    if max_epoch > 0:
        cmd += ["--max-epoch", str(max_epoch)]
    if only:
        cmd += ["--only", only]
    log_fh = open(AUTOTRAIN_LOG, "a")
    _autotrain_proc = subprocess.Popen(
        cmd,
        cwd=ROOT,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        start_new_session=True,  # own process group so stop doesn't kill serve.py
    )
    return {"ok": True, "pid": _autotrain_proc.pid, "max_epoch": max_epoch,
            "only": only}


def _stop_autotrain():
    global _autotrain_proc
    if not _is_running():
        return {"ok": True, "msg": "Not running"}
    if _autotrain_proc is None:
        with open(_stop_request(), "a"):
            pass
        return {"ok": True, "msg": "Stopping after this training block"}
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


_checkpoint_job = {}


def _queue_checkpoint(pretrain):
    global _checkpoint_job
    if _checkpoint_job.get("running"):
        return {"ok": False, "error": "A checkpoint is already building"}
    job = {"ok": True, "running": True, "id": uuid.uuid4().hex}
    _checkpoint_job = job

    def build():
        try:
            result = _new_checkpoint(direct_pack=True, pretrain=pretrain)
        except Exception as exc:
            result = {"ok": False, "error": str(exc)}
        job.update(result, running=False)

    threading.Thread(target=build, name="checkpoint-builder").start()
    return job.copy()


def _new_checkpoint(direct_pack=False, pretrain=False):
    """Clear dashboard history and create a fresh checkpoint from saved feed sources."""
    if _is_running():
        return {"ok": False, "error": "Stop training first"}

    # Build fresh checkpoint via subprocess
    script = os.path.join(ROOT, "scripts", "new_checkpoint.py")
    result = subprocess.run(
        [sys.executable, "-u", script] + (["--direct-pack"] if direct_pack else []) + (["--pretrain"] if pretrain else []),
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=None if pretrain else 120,
    )
    if result.returncode != 0:
        return {"ok": False, "error": result.stderr[-500:] if result.stderr else "Unknown error"}
    return {"ok": True, "msg": result.stdout.strip().splitlines()[-1]}


def _db_checkpoint(db, action, name=""):
    if action not in ("list", "save") and _is_running():
        return {"ok": False, "error": "Stop training before changing the active database."}
    try:
        if ROOT not in sys.path:
            sys.path.insert(0, ROOT)
        from scripts.db_checkpoint import manage
        return manage(db, action, name)
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def _list_checkpoints():
    """List available .pt checkpoint files, newest first."""
    ckpt_dir = os.path.join(ROOT, "checkpoints")
    if not os.path.isdir(ckpt_dir):
        return {"checkpoints": []}
    files = []
    for name in os.listdir(ckpt_dir):
        if not name.endswith(".pt"):
            continue
        p = os.path.join(ckpt_dir, name)
        stat = os.stat(p)
        files.append({
            "name": name,
            "size_mb": round(stat.st_size / 1_048_576, 1),
            "modified": int(stat.st_mtime),
        })
    files.sort(key=lambda f: f["modified"], reverse=True)
    # Mark which one is currently active
    active = _find_checkpoint()
    active_name = os.path.basename(active) if active else None
    return {"checkpoints": files, "active": active_name}


def _restore_checkpoint(name):
    if _checkpoint_job.get("running"):
        return {"ok": False, "error": "Wait for checkpoint creation to finish"}
    """Restore a checkpoint by making it the active one.

    Copies the selected file to the active checkpoint path.
    Training must be stopped first.
    """
    if _is_running():
        return {"ok": False, "error": "Stop training first"}

    ckpt_dir = os.path.join(ROOT, "checkpoints")
    if os.path.basename(name) != name or not name.endswith(".pt"):
        return {"ok": False, "error": "Invalid checkpoint name"}
    if name.startswith("saved_ep"):
        result = subprocess.run(
            [sys.executable, os.path.join(ROOT, "scripts", "new_checkpoint.py"), "--restore", name],
            cwd=ROOT, capture_output=True, text=True, timeout=120)
        if result.returncode:
            return {"ok": False, "error": result.stderr[-500:]}
        return {"ok": True, "msg": result.stdout.strip().splitlines()[-1]}
    source = os.path.join(ckpt_dir, name)
    if not os.path.exists(source):
        return {"ok": False, "error": f"Checkpoint not found: {name}"}

    # Target is always the first entry in _find_checkpoint's search list
    target = os.path.join(ckpt_dir, "incremental_v44_rewhead.pt")

    if os.path.abspath(source) == os.path.abspath(target):
        return {"ok": True, "msg": "Already the active checkpoint"}

    import shutil
    import time
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    from src.utils.run_io import atomic_output, check_space, exclusive_run
    try:
        with exclusive_run(os.path.join(ckpt_dir, ".auto_train.lock")), \
                exclusive_run(os.path.join(ckpt_dir, ".trainer.lock")):
            size = os.path.getsize(source)
            if os.path.exists(target):
                check_space(ckpt_dir, size + os.path.getsize(target))
                backup = os.path.join(ckpt_dir, f"pre_restore_backup_{time.time_ns()}.pt")
                with open(target, "rb") as src, atomic_output(backup, "wb") as dest:
                    shutil.copyfileobj(src, dest)
            check_space(ckpt_dir, size)
            with open(source, "rb") as src, atomic_output(target, "wb") as dest:
                shutil.copyfileobj(src, dest)
    except Exception as e:
        return {"ok": False, "error": str(e)}

    return {"ok": True, "msg": f"Restored {name} → {os.path.basename(target)}"}


def _is_sandbox_running():
    global _sandbox_proc
    if _sandbox_proc is None:
        return False
    poll = _sandbox_proc.poll()
    if poll is not None:
        _sandbox_proc = None
        return False
    return True


def _start_sandbox(rounds=20, greedy=False):
    if _checkpoint_job.get("running"):
        return {"ok": False, "error": "Wait for checkpoint creation to finish"}
    global _sandbox_proc
    if _is_sandbox_running():
        return {"ok": False, "error": "Sandbox already running"}
    if _is_running():
        return {"ok": False, "error": "Use Stop Train before starting a manual sandbox session."}
    os.makedirs(os.path.dirname(SANDBOX_LOG), exist_ok=True)
    cmd = [sys.executable, "-u", SANDBOX_SCRIPT, "--rounds", str(rounds)]
    if greedy:
        cmd.append("--greedy")
    _sandbox_proc = subprocess.Popen(
        cmd, cwd=ROOT,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    return {"ok": True, "pid": _sandbox_proc.pid, "rounds": rounds, "greedy": greedy}


def _stop_sandbox():
    global _sandbox_proc
    if not _is_sandbox_running():
        return {"ok": True, "msg": "Not running"}
    pid = _sandbox_proc.pid
    try:
        os.killpg(os.getpgid(pid), signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        _sandbox_proc.terminate()
    try:
        _sandbox_proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            _sandbox_proc.kill()
    _sandbox_proc = None
    return {"ok": True, "pid": pid, "msg": "Stopped"}


SNAPSHOT_DIR = os.path.join(ROOT, "data", "sandbox_snapshots")


def _list_snapshots():
    """List available sandbox snapshots with metadata."""
    if not os.path.isdir(SNAPSHOT_DIR):
        return {"snapshots": []}
    files = sorted(
        [f for f in os.listdir(SNAPSHOT_DIR) if f.endswith(".json")],
        key=lambda f: os.path.getmtime(os.path.join(SNAPSHOT_DIR, f)),
        reverse=True,
    )
    snapshots = []
    for f in files[:50]:  # last 50
        path = os.path.join(SNAPSHOT_DIR, f)
        try:
            with open(path) as fh:
                d = json.load(fh)
            snapshots.append({
                "file": f,
                "epoch": d.get("epoch"),
                "timestamp": d.get("timestamp"),
                "max_steps": d.get("max_steps"),
                "greedy": d.get("greedy"),
                "wm_nodes": d.get("wm_nodes"),
                "wm_edges": d.get("wm_edges"),
                "steps_count": len(d.get("steps", [])),
                "rounds": d.get("summary", {}).get("rounds_completed", 0),
            })
        except Exception:
            continue
    return {"snapshots": snapshots}


def _read_snapshot(filename):
    """Read a specific sandbox snapshot file."""
    if not filename or ".." in filename or "/" in filename:
        return {"error": "Invalid filename"}
    path = os.path.join(SNAPSHOT_DIR, filename)
    if not os.path.exists(path):
        return {"error": "Snapshot not found"}
    try:
        with open(path) as f:
            d = json.load(f)
        # Adapt to dashboard format
        steps = d.get("steps", [])
        summary = d.get("summary", {})
        return {
            "running": False,
            "info": {
                "epoch": d.get("epoch"),
                "wm_nodes": d.get("wm_nodes"),
                "wm_edges": d.get("wm_edges"),
            },
            "steps": steps,
            "summary": {
                "status": "done",
                "comparison": summary.get("comparison"),
                "absorptions": summary.get("absorptions"),
                "game_attempts": summary.get("game_attempts"),
                "game_correct": summary.get("game_correct"),
                "control_counts": summary.get("control_counts", {}),
                "page_visits": summary.get("page_visits", {}),
                "rounds_completed": summary.get("rounds_completed", 0),
                "total_steps": summary.get("total_steps", len(steps)),
                "elapsed_sec": summary.get("elapsed_sec", 0),
                "avg_confidence": summary.get("avg_confidence"),
                "avg_novelty": summary.get("avg_novelty"),
                "avg_familiarity": summary.get("avg_familiarity"),
                "avg_value": summary.get("avg_value"),
                "text_outputs": summary.get("text_outputs", []),
            },
        }
    except Exception as e:
        return {"error": str(e)}


def _read_sandbox_data():
    """Read sandbox JSONL output for the dashboard."""
    if not os.path.exists(SANDBOX_LOG):
        return {"running": False, "steps": [], "header": None, "summary": None}
    try:
        lines = []
        with open(SANDBOX_LOG) as f:
            for line in f:
                line = line.strip()
                if line:
                    lines.append(json.loads(line))
    except (json.JSONDecodeError, OSError):
        return {"running": _is_sandbox_running(), "steps": [], "header": None, "summary": None}

    header = None
    info = None
    steps = []
    summary = None
    for entry in lines:
        t = entry.get("type")
        if t == "header":
            header = entry
        elif t == "info":
            info = entry
        elif t == "step":
            steps.append(entry)
        elif t == "summary":
            summary = entry
        elif t == "comparison" and summary is not None:
            summary["comparison"] = entry
        elif t == "error":
            return {"running": False, "steps": [], "header": header,
                    "summary": None, "error": entry.get("msg")}

    return {
        "running": _is_sandbox_running(),
        "header": header,
        "info": info,
        "steps": steps,
        "summary": summary,
    }


def _run_sleepstate():
    """Run sleepstate on the WM in the current checkpoint."""
    if _is_running():
        return {"ok": False, "error": "Stop training first"}
    sys.path.insert(0, ROOT)
    from src.utils.run_io import exclusive_run
    try:
        with exclusive_run(os.path.join(ROOT, "checkpoints", ".trainer.lock")):
            return _sleep_checkpoint()
    except RuntimeError as exc:
        return {"ok": False, "error": str(exc)}


def _sleep_checkpoint():
    from src.utils.run_io import atomic_output
    from src.world_model.capacity import budgets
    ckpt_path = _find_checkpoint()
    if not ckpt_path:
        return {"ok": False, "error": "No checkpoint found"}
    try:
        import torch
        sys.path.insert(0, ROOT)
        from src.world_model.token_graph_world_model import TokenGraphWorldModel
        ckpt = torch.load(ckpt_path, weights_only=False, map_location="cpu")
        if "wm_state" not in ckpt:
            return {"ok": False, "error": "No WM state in checkpoint"}
        wm = TokenGraphWorldModel()
        wm.load_state_dict(ckpt["wm_state"])
        before_nodes = len(wm.vocab)
        before_edges = len(wm._edges) + wm.split_count
        limit, edges = budgets({})
        config = os.path.join(DASHBOARD_DIR, "config.json")
        if os.path.exists(config):
            with open(config) as f:
                limit, edges = budgets(json.load(f))
        stats = wm.sleepstate(consolidate=True, decompose=True,
                              recompose=True, forget=True, node_limit=limit, edge_limit=edges,
                              forget_chance=1.0, verbose=False)
        after_nodes = len(wm.vocab)
        after_edges = len(wm._edges) + wm.split_count
        ckpt["wm_state"] = wm.state_dict()
        with atomic_output(ckpt_path, "wb") as out:
            torch.save(ckpt, out)
        return {"ok": True,
                "before_nodes": before_nodes, "before_edges": before_edges,
                "after_nodes": after_nodes, "after_edges": after_edges,
                "edges_removed": stats.get("edges_removed", 0),
                "nodes_tombstoned": stats.get("nodes_tombstoned", 0)}
    except Exception as e:
        return {"ok": False, "error": str(e)}


class DashboardHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=DASHBOARD_DIR, **kwargs)

    def do_GET(self):
        if self.path.startswith("/checkpoint-job/"):
            key = self.path.split("?",1)[0].rsplit("/",1)[-1]
            if key and _checkpoint_job.get("id") == key:
                return self._json_response(_checkpoint_job.copy())
            return self._json_response({"ok": False, "error": "Checkpoint status unavailable. Check the active checkpoint before retrying."})
        if self.path.split('?',1)[0] == '/experience':
            if self.client_address[0] not in ('127.0.0.1','::1'):
                return self._json_response({"error":"Open this dashboard on localhost"})
            return self._json_response(experience.inventory())
        if self.path == "/world-feed":
            return self._json_response(_feed_status())
        if self.path.startswith("/data"):
            self._json_response(self._read_history())
        elif self.path.startswith("/status"):
            if ROOT not in sys.path:
                sys.path.insert(0, ROOT)
            from src.utils.run_io import training_storage
            storage = training_storage(os.path.join(ROOT, "checkpoints", "incremental_v44_rewhead.pt"))
            running = _is_running() and not _feeding()
            try:
                with open(os.path.join(ROOT, "checkpoints", ".dashboard-session")) as f:
                    session = f.read().strip() if running else None
            except OSError:
                session = None
            self._json_response({"running": running, "session": session, "storage": storage, "stopping": os.path.exists(_stop_request()),
                                 "pid": _autotrain_proc.pid if _autotrain_proc else None})
        elif self.path.startswith("/start"):
            # Parse query params (e.g. /start?max_epoch=300&only=Sequence,TokenMath)
            from urllib.parse import urlparse, parse_qs
            qs = parse_qs(urlparse(self.path).query)
            max_epoch = int(qs["max_epoch"][0]) if "max_epoch" in qs else 0
            only = qs["only"][0] if "only" in qs else ""
            self._json_response(_start_autotrain(max_epoch=max_epoch, only=only))
        elif self.path.startswith("/stop"):
            self._json_response(_stop_autotrain())
        elif self.path.startswith("/new-checkpoint"):
            self._json_response(_new_checkpoint())
        elif self.path.startswith("/sleepstate"):
            self._json_response(_run_sleepstate())
        elif self.path.startswith("/log"):
            self._json_response(self._read_log())
        elif self.path.split("?", 1)[0] == "/world-view":
            if self.client_address[0] not in ("127.0.0.1", "::1"):
                return self._json_response({"error": "Open this dashboard on localhost"})
            from urllib.parse import parse_qs, urlsplit
            if ROOT not in sys.path:
                sys.path.insert(0, ROOT)
            from scripts.world_view import request_view
            query = parse_qs(urlsplit(self.path).query, keep_blank_values=True)
            token = query.get("token", [None])[0]
            search = query.get("search", [""])[0]
            try:
                self._json_response(request_view(token, search[:100]))
            except (OSError, ValueError) as exc:
                self._json_response({"error": str(exc)})
        elif self.path.startswith("/wm-state"):
            self._json_response(self._read_wm_state())
        elif self.path.startswith("/config"):
            self._json_response(self._read_config())
        elif self.path.startswith("/an-state"):
            self._json_response(self._read_an_state())
        elif self.path.startswith("/gentrain-db"):
            self._json_response(self._read_gentrain_db())
        elif self.path.startswith("/textprod-db"):
            self._json_response(self._read_textprod_db())
        elif self.path.startswith("/math-db"):
            self._json_response(self._read_math_db())
        elif self.path.startswith("/wikicomp-db"):
            self._json_response(self._read_wikicomp_db())
        elif self.path.startswith("/clear-db-stats"):
            self._json_response({"ok": False, "error": "Refresh the Questions tab to manage database checkpoints."})
        elif self.path.startswith("/checkpoints/list"):
            self._json_response(_list_checkpoints())
        elif self.path.startswith("/checkpoints/restore"):
            from urllib.parse import urlparse, parse_qs
            qs = parse_qs(urlparse(self.path).query)
            name = qs.get("name", [""])[0]
            self._json_response(_restore_checkpoint(name))
        elif self.path.startswith("/sandbox/snapshots/data"):
            from urllib.parse import urlparse, parse_qs
            qs = parse_qs(urlparse(self.path).query)
            fname = qs.get("file", [""])[0]
            self._json_response(_read_snapshot(fname))
        elif self.path.startswith("/sandbox/snapshots"):
            self._json_response(_list_snapshots())
        elif self.path.startswith("/sandbox/start"):
            from urllib.parse import urlparse, parse_qs
            qs = parse_qs(urlparse(self.path).query)
            rounds = int(qs["rounds"][0]) if "rounds" in qs else 20
            greedy = qs.get("greedy", ["0"])[0] == "1"
            self._json_response(_start_sandbox(rounds=rounds, greedy=greedy))
        elif self.path.startswith("/sandbox/stop"):
            self._json_response(_stop_sandbox())
        elif self.path == "/graph-run":
            if ROOT not in sys.path:
                sys.path.insert(0, ROOT)
            from dashboard.graph_job import status as graph_status
            self._json_response(graph_status())
        elif self.path == "/sandbox/progress":
            from pathlib import Path
            if ROOT not in sys.path:
                sys.path.insert(0,ROOT)
            from scripts.sandbox_progress import windows
            try:
                self._json_response(windows(Path(ROOT)))
            except (OSError, ValueError, KeyError, TypeError):
                self._json_response({"error":"Session history unavailable"})
        elif self.path.startswith("/sandbox/data"):
            self._json_response(_read_sandbox_data())
        else:
            super().do_GET()

    def do_POST(self):
        if self.path in ("/experience", "/world-feed"):
            try:
                host=self.headers.get('Host','')
                if (self.client_address[0] not in ('127.0.0.1','::1')
                        or host.split(':')[0] not in ('localhost','127.0.0.1')
                        or self.headers.get('Origin') != 'http://'+host):
                    raise ValueError("Start jobs from the local dashboard")
                n=int(self.headers.get('Content-Length',0))
                if self.headers.get_content_type()!='application/json' or not 0<n<=2048:
                    raise ValueError("Expected JSON job settings")
                params = json.loads(self.rfile.read(n))
                if self.path == "/world-feed":
                    return self._json_response(_start_feed(params))
                experience.start(params)
                return self._json_response({"ok":True})
            except (ValueError,TypeError,OSError) as exc:
                return self._json_response({"ok":False,"error":str(exc)})
        if self.path == "/graph-run":
            try:
                host = self.headers.get('Host', '')
                if (self.client_address[0] not in ('127.0.0.1', '::1')
                        or host.split(':')[0] not in ('localhost', '127.0.0.1')
                        or self.headers.get('Origin') != 'http://' + host):
                    raise ValueError("Start jobs from the local dashboard")
                n = int(self.headers.get('Content-Length', 0))
                if self.headers.get_content_type() != 'application/json' or not 0 < n <= 2048:
                    raise ValueError("Expected JSON settings")
                params = json.loads(self.rfile.read(n))
                if ROOT not in sys.path:
                    sys.path.insert(0, ROOT)
                from dashboard.graph_job import handle as graph_handle
                return self._json_response(graph_handle(params))
            except (ValueError, TypeError, OSError) as exc:
                return self._json_response({"ok": False, "error": str(exc)})
        if self.path == "/new-direct-checkpoint":
            try:
                size = int(self.headers.get("Content-Length", 0))
                if self.headers.get_content_type() != "application/json" or not 0 < size <= 128:
                    raise ValueError("Expected a JSON request")
                params = json.loads(self.rfile.read(size))
                background = isinstance(params, dict) and params.pop("background", False) is True
                if params not in ({"mode": "direct_v1"}, {"mode":"pretrained_direct_v1"}):
                    raise ValueError("Expected direct_v1")
            except ValueError as exc:
                return self._json_response({"ok": False, "error": str(exc)})
            if background:
                return self._json_response(_queue_checkpoint(params["mode"] == "pretrained_direct_v1"))
            return self._json_response(_new_checkpoint(direct_pack=True, pretrain=params["mode"]=="pretrained_direct_v1"))
        if self.path == "/db-checkpoint":
            try:
                if self.headers.get_content_type() != "application/json":
                    raise ValueError("Expected a JSON request")
                length = int(self.headers.get("Content-Length", 0))
                if not 0 < length <= 4096:
                    raise ValueError("Invalid request size")
                req = json.loads(self.rfile.read(length))
                result = _db_checkpoint(req["db"], req["action"], req.get("name", ""))
            except (ValueError, KeyError, TypeError) as exc:
                result = {"ok": False, "error": str(exc)}
            return self._json_response(result)
        if self.path.startswith("/an-config"):
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length)
            try:
                config = json.loads(body)
                config_path = os.path.join(ROOT, "dashboard", "config.json")
                # Merge with existing config
                existing = {}
                if os.path.exists(config_path):
                    with open(config_path) as f:
                        existing = json.load(f)
                if ROOT not in sys.path:
                    sys.path.insert(0, ROOT)
                from src.utils.run_io import atomic_output
                from src.world_model.capacity import budgets
                budgets(config)
                existing.update(config)
                with atomic_output(config_path) as f:
                    json.dump(existing, f, indent=2)
                self._json_response({"ok": True})
            except Exception as e:
                self._json_response({"ok": False, "error": str(e)})
        else:
            self.send_response(404)
            self.end_headers()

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

    def _read_config(self):
        config_path = os.path.join(ROOT, "dashboard", "config.json")
        if os.path.exists(config_path):
            with open(config_path) as f:
                return json.load(f)
        return {}

    def _read_wm_state(self):
        """Read WM diagnostics from checkpoint."""
        import torch
        ckpt_path = _find_checkpoint()

        # Read feed config
        config_path = os.path.join(ROOT, "dashboard", "config.json")
        feed_config = {}
        config = {}
        if os.path.exists(config_path):
            try:
                with open(config_path) as f:
                    config = json.load(f)
                    feed_config = config.get("wm_feed_sources", {})
            except Exception:
                pass

        # Corpus source breakdown
        corpus_sources = {}
        corpus_path = os.path.join(ROOT, "data", "text_corpus", "corpus.json")
        if os.path.exists(corpus_path):
            try:
                with open(corpus_path) as f:
                    import json as _j
                    cdata = _j.load(f)
                corpus_sources = cdata.get("sources", {})
            except Exception:
                pass

        base_result = {
            "feed_config": feed_config,
            "node_limit": config.get("wm_node_limit", 15000),
            "corpus_sources": corpus_sources,
        }

        if not ckpt_path or not os.path.exists(ckpt_path):
            return {**base_result, "loaded": False, "source": "none",
                    "nodes": 0, "edges": 0, "sequences": 0, "tokens_observed": 0,
                    "vocab_size": 0, "epoch": None,
                    "avg_frequency": 0, "max_frequency": 0, "min_frequency": 0,
                    "avg_stability": 0, "avg_edge_weight": 0, "max_edge_weight": 0,
                    "avg_neighbors": 0, "max_neighbors": 0, "top_tokens": []}
        try:
            ckpt = torch.load(ckpt_path, weights_only=False, map_location="cpu")
        except Exception as e:
            return {**base_result, "loaded": False, "error": str(e)}

        wm_state = ckpt.get("wm_state", {})
        # state_dict keys don't have leading underscores
        vocab = wm_state.get("vocab", {})
        edges_dict = wm_state.get("edges", {})
        nodes = len(vocab)  # Live nodes, excluding forgotten slots
        edges = len(edges_dict) + sum(len(v) for v in wm_state.get("split_edges", {}).values())
        source = "checkpoint" if nodes > 0 else "empty"

        tokens_observed = wm_state.get("total_tokens_observed", 0)
        frequencies = wm_state.get("node_frequency", [])
        stabilities = wm_state.get("node_stability", [])
        sequences = wm_state.get("token_sequences", [])

        avg_freq = sum(frequencies) / max(nodes, 1) if frequencies else 0
        avg_stab = sum(stabilities) / max(nodes, 1) if stabilities else 0
        max_freq = max(frequencies) if frequencies else 0
        min_freq = min(frequencies) if frequencies else 0

        # Edge values are [weight, ema, count, ...] lists — extract first element as weight
        edge_weights = []
        for v in edges_dict.values():
            edge_weights.append(v[0] if isinstance(v, (list, tuple)) else v)
        avg_edge_w = sum(edge_weights) / max(len(edge_weights), 1) if edge_weights else 0
        max_edge_w = max(edge_weights) if edge_weights else 0

        # Build token→frequency mapping using vocab (token→node_id) + frequency list
        token_freq_pairs = []
        for token, node_id in vocab.items():
            if node_id < len(frequencies):
                token_freq_pairs.append((frequencies[node_id], token))
        token_freq_pairs.sort(reverse=True)
        top_tokens = [{"token": t, "freq": int(f)} for f, t in token_freq_pairs[:100]]

        # Neighbors from edge keys (strings like "0,1")
        nb_counts_map = {}
        for key in edges_dict:
            parts = str(key).split(",")
            if len(parts) == 2:
                nb_counts_map[parts[0]] = nb_counts_map.get(parts[0], 0) + 1
                nb_counts_map[parts[1]] = nb_counts_map.get(parts[1], 0) + 1
        nb_counts = list(nb_counts_map.values()) if nb_counts_map else []
        avg_neighbors = sum(nb_counts) / max(len(nb_counts), 1) if nb_counts else 0
        max_neighbors = max(nb_counts) if nb_counts else 0

        # TextGen info
        tg_info = {"available": False}
        tg_state = ckpt.get("textgen_state")
        if tg_state and tg_state.get("trained"):
            tg_cfg = tg_state.get("config", {})
            tg_info = {
                "available": True,
                "trained": True,
                "vocab_size": len(tg_state.get("token_to_id", {})),
                "backend": tg_cfg.get("backend", "unknown"),
                "d_model": tg_cfg.get("embed_dim", 0),
                "num_layers": tg_cfg.get("num_layers", 0),
                "max_seq_len": tg_cfg.get("max_seq_len", 0),
            }

        return {
            **base_result,
            "loaded": True,
            "source": source,
            "input_mode": wm_state.get("input_mode", "bands"),
            "initial_feed": ckpt.get("initial_feed"),
            "nodes": nodes,
            "edges": edges,
            "sequences": len(sequences),
            "tokens_observed": tokens_observed,
            "vocab_size": len(vocab),
            "avg_frequency": round(avg_freq, 1),
            "max_frequency": max_freq,
            "min_frequency": min_freq,
            "avg_stability": round(avg_stab, 3),
            "avg_edge_weight": round(avg_edge_w, 3),
            "max_edge_weight": round(max_edge_w, 3),
            "avg_neighbors": round(avg_neighbors, 1),
            "max_neighbors": max_neighbors,
            "top_tokens": top_tokens,
            "epoch": ckpt.get("epoch"),
            "textgen": tg_info,
        }

    def _read_an_state(self):
        """Read AN weight stats from checkpoint."""
        import torch
        ckpt_path = _find_checkpoint()
        if not ckpt_path:
            return {"policy_weights": [], "scoring_weights": [],
                    "policy_lr": None, "scoring_lr": None}
        try:
            ckpt = torch.load(ckpt_path, weights_only=False, map_location="cpu")
        except Exception as e:
            return {"error": str(e)}

        def weight_stats(state_dict):
            result = []
            for name, param in sorted(state_dict.items()):
                entry = {"name": name, "shape": str(list(param.shape)),
                         "numel": param.numel()}
                if param.is_floating_point() and param.numel() > 0:
                    entry["mean"] = float(param.mean())
                    entry["std"] = float(param.std()) if param.numel() > 1 else 0.0
                    entry["absmax"] = float(param.abs().max())
                result.append(entry)
            return result

        policy_lr = None
        if "opt_state" in ckpt and "param_groups" in ckpt["opt_state"]:
            policy_lr = ckpt["opt_state"]["param_groups"][0].get("lr")
        scoring_lr = None
        if "scoring_opt_state" in ckpt and "param_groups" in ckpt["scoring_opt_state"]:
            scoring_lr = ckpt["scoring_opt_state"]["param_groups"][0].get("lr")

        return {
            "policy_weights": weight_stats(ckpt.get("an_state", {})),
            "scoring_weights": weight_stats(ckpt.get("scoring_an_state", {})),
            "policy_lr": policy_lr,
            "scoring_lr": scoring_lr,
            "epoch": ckpt.get("epoch"),
        }

    def _read_gentrain_db(self):
        """Read GenTrain question DB stats for dashboard."""
        db_path = os.path.join(ROOT, "data", "gentrain_db.json")
        if not os.path.exists(db_path):
            return {"error": "gentrain_db.json not found", "questions": [], "summary": {}}
        try:
            with open(db_path) as f:
                data = json.load(f)
        except Exception as e:
            return {"error": str(e), "questions": [], "summary": {}}

        qs = data.get("questions", [])
        active = [q for q in qs if not q.get("retired", False)]
        retired = [q for q in qs if q.get("retired", False)]

        # Tier stats
        tiers = {}
        for q in active:
            t = q.get("difficulty_tier", 0)
            if t not in tiers:
                tiers[t] = {"count": 0, "attempts": 0, "correct": 0}
            tiers[t]["count"] += 1
            tiers[t]["attempts"] += q.get("attempts", 0)
            tiers[t]["correct"] += q.get("correct", 0)

        # Domain stats
        domains = {}
        for q in active:
            for d in q.get("domain_tags", ["general"]):
                if d not in domains:
                    domains[d] = {"count": 0, "attempts": 0, "correct": 0}
                domains[d]["count"] += 1
                domains[d]["attempts"] += q.get("attempts", 0)
                domains[d]["correct"] += q.get("correct", 0)

        # Retirement reasons
        retire_reasons = {}
        for q in retired:
            r = q.get("retire_reason", "unknown")
            retire_reasons[r] = retire_reasons.get(r, 0) + 1

        # Build question list sorted by success rate (easiest first)
        q_list = []
        for q in sorted(qs, key=lambda q: (
                1 if q.get("retired") else 0,
                -(q["correct"] / q["attempts"]) if q.get("attempts", 0) > 0 else 1,
                -q.get("attempts", 0))):
            att = q.get("attempts", 0)
            cor = q.get("correct", 0)
            q_list.append({
                "id": q.get("id", "?"),
                "tier": q.get("difficulty_tier", 0),
                "attempts": att,
                "correct": cor,
                "rate": round(cor / att, 3) if att > 0 else None,
                "retired": q.get("retired", False),
                "retire_reason": q.get("retire_reason"),
                "context": " ".join(q.get("context_tokens", []))[:80],
                "answer": " ".join(q.get("masked_tokens", [])),
                "mask_len": q.get("mask_len", 1),
                "domains": q.get("domain_tags", []),
            })

        summary = {
            "total": len(qs),
            "active": len(active),
            "retired": len(retired),
            "total_attempts": data.get("stats", {}).get("total_attempts", 0),
            "passages": len(data.get("passages", [])),
            "tiers": {str(k): v for k, v in sorted(tiers.items())},
            "domains": domains,
            "retire_reasons": retire_reasons,
        }

        return {"questions": q_list, "summary": summary}

    def _read_textprod_db(self):
        """Read TextProd question DB stats for dashboard."""
        db_path = os.path.join(ROOT, "data", "textprod_db.json")
        if not os.path.exists(db_path):
            return {"error": "textprod_db.json not found", "questions": [], "summary": {}}
        try:
            with open(db_path) as f:
                data = json.load(f)
        except Exception as e:
            return {"error": str(e), "questions": [], "summary": {}}

        qs = data.get("questions", [])
        active = [q for q in qs if not q.get("retired", False)]
        retired = [q for q in qs if q.get("retired", False)]

        tiers = {}
        for q in active:
            t = q.get("difficulty_tier", 0)
            if t not in tiers:
                tiers[t] = {"count": 0, "attempts": 0, "correct": 0}
            tiers[t]["count"] += 1
            tiers[t]["attempts"] += q.get("attempts", 0)
            tiers[t]["correct"] += q.get("correct_count", q.get("correct", 0))

        retire_reasons = {}
        for q in retired:
            r = q.get("retire_reason", "unknown")
            retire_reasons[r] = retire_reasons.get(r, 0) + 1

        def _get_correct(q):
            return q.get("correct_count", q.get("correct", 0))

        types = {}
        for q in qs:
            kind = q.get("q_type") or "other"
            types.setdefault(kind, {"count": 0})["count"] += 1

        q_list = []
        for q in sorted(qs, key=lambda q: (
                1 if q.get("retired") else 0,
                -(_get_correct(q) / q["attempts"]) if q.get("attempts", 0) > 0 else 1,
                -q.get("attempts", 0))):
            att = q.get("attempts", 0)
            cor = _get_correct(q)
            # Support both old format (masked_tokens list) and new (answer string)
            answer = q.get("answer", "")
            if not answer:
                masked = q.get("masked_tokens", [])
                answer = " ".join(masked) if masked else ""
            q_list.append({
                "id": q.get("id", "?"),
                "tier": q.get("difficulty_tier", 0),
                "attempts": att,
                "correct": cor,
                "rate": round(cor / att, 3) if att > 0 else None,
                "retired": q.get("retired", False),
                "retire_reason": q.get("retire_reason"),
                "context": " ".join(q.get("context_tokens", []))[:80],
                "answer": answer,
                "q_type": q.get("q_type") or "other",
                **({q["generate"]: q["media_target"],
                    q["generate"]+"_level": q.get(q["generate"]+"_level"),
                    "answer": "Target " + answer} if q.get("generate") in ("image","audio") else {}),
                **({"audio": q["audio"], "audio_level": q.get("audio_level")}
                   if "audio" in q else {}),
                **({"label_attempts": q.get("label_attempts",0), "label_hits": q.get("label_hits",0)}
                   if "audio" in q or "image" in q else {}),
                **({"image": q["image"], "image_level": q.get("image_level")}
                   if "image" in q else {}),
                "source": q.get("source", ""),
            })

        attempted = [q for q in active if q.get("attempts")]
        recent = [q for q in attempted if q.get("recent_results")]
        def lifetime(q):
            return _get_correct(q) / q["attempts"]

        def recent_rate(q):
            window = q["recent_results"][-10:]
            return window.count("1") / len(window)

        summary = {
            "solved_once": sum(_get_correct(q) > 0 for q in active),
            "avg_accuracy": sum(map(lifetime, attempted)) / len(attempted) if attempted else None,
            "recent_count": len(recent),
            "recent_accuracy": sum(map(recent_rate, recent)) / len(recent) if recent else None,
            "avg_gain": (sum(recent_rate(q) - lifetime(q) for q in recent)
                         / len(recent) if recent else None),
            "types": types,
            "total": len(qs),
            "active": len(active),
            "retired": len(retired),
            "total_attempts": data.get("stats", {}).get("total_attempts", 0),
            "tiers": {str(k): v for k, v in sorted(tiers.items())},
            "retire_reasons": retire_reasons,
        }

        return {"questions": q_list, "summary": summary}

    def _read_math_db(self):
        """Read Math question DB stats for dashboard."""
        db_path = os.path.join(ROOT, "data", "math_db.json")
        if not os.path.exists(db_path):
            return {"error": "math_db.json not found", "questions": [], "summary": {}}
        try:
            with open(db_path) as f:
                data = json.load(f)
        except Exception as e:
            return {"error": str(e), "questions": [], "summary": {}}

        qs = data.get("questions", [])
        active = [q for q in qs if not q.get("retired", False)]
        retired = [q for q in qs if q.get("retired", False)]

        tiers = {}
        for q in active:
            t = q.get("difficulty_tier", 0)
            if t not in tiers:
                tiers[t] = {"count": 0, "attempts": 0, "correct": 0}
            tiers[t]["count"] += 1
            tiers[t]["attempts"] += q.get("attempts", 0)
            tiers[t]["correct"] += q.get("correct_count", 0)

        types = {}
        for q in active:
            qt = q.get("q_type", "unknown")
            if qt not in types:
                types[qt] = {"count": 0, "attempts": 0, "correct": 0}
            types[qt]["count"] += 1
            types[qt]["attempts"] += q.get("attempts", 0)
            types[qt]["correct"] += q.get("correct_count", 0)

        retire_reasons = {}
        for q in retired:
            r = q.get("retire_reason", "unknown")
            retire_reasons[r] = retire_reasons.get(r, 0) + 1

        q_list = []
        for q in sorted(qs, key=lambda q: (
                1 if q.get("retired") else 0,
                -(q["correct_count"] / q["attempts"]) if q.get("attempts", 0) > 0 else 1,
                -q.get("attempts", 0))):
            att = q.get("attempts", 0)
            cor = q.get("correct_count", 0)
            q_list.append({
                "id": q.get("id", "?"),
                "tier": q.get("difficulty_tier", 0),
                "attempts": att,
                "correct": cor,
                "rate": round(cor / att, 3) if att > 0 else None,
                "retired": q.get("retired", False),
                "retire_reason": q.get("retire_reason"),
                "context": " ".join(q.get("context_tokens", []))[:80],
                "answer": q.get("correct", ""),
                "q_type": q.get("q_type", ""),
                "domains": [],
            })

        summary = {
            "total": len(qs),
            "active": len(active),
            "retired": len(retired),
            "total_attempts": data.get("stats", {}).get("total_attempts", 0),
            "tiers": {str(k): v for k, v in sorted(tiers.items())},
            "types": types,
            "retire_reasons": retire_reasons,
        }

        return {"questions": q_list, "summary": summary}

    def _read_wikicomp_db(self):
        """Read WikiComp question DB stats for dashboard."""
        db_path = os.path.join(ROOT, "data", "wikicomp_db.json")
        if not os.path.exists(db_path):
            return {"error": "wikicomp_db.json not found", "questions": [], "summary": {}}
        try:
            with open(db_path) as f:
                data = json.load(f)
        except Exception as e:
            return {"error": str(e), "questions": [], "summary": {}}

        qs = data.get("questions", [])
        active = [q for q in qs if not q.get("retired", False)]
        retired = [q for q in qs if q.get("retired", False)]

        tiers = {}
        for q in active:
            t = q.get("difficulty_tier", 0)
            if t not in tiers:
                tiers[t] = {"count": 0, "attempts": 0, "correct": 0}
            tiers[t]["count"] += 1
            tiers[t]["attempts"] += q.get("attempts", 0)
            tiers[t]["correct"] += q.get("correct_count", 0)

        retire_reasons = {}
        for q in retired:
            r = q.get("retire_reason", "unknown")
            retire_reasons[r] = retire_reasons.get(r, 0) + 1

        q_list = []
        for q in sorted(qs, key=lambda q: (
                1 if q.get("retired") else 0,
                -(q["correct_count"] / q["attempts"]) if q.get("attempts", 0) > 0 else 1,
                -q.get("attempts", 0))):
            att = q.get("attempts", 0)
            cor = q.get("correct_count", 0)
            q_list.append({
                "id": q.get("id", "?"),
                "tier": q.get("difficulty_tier", 0),
                "attempts": att,
                "correct": cor,
                "rate": round(cor / att, 3) if att > 0 else None,
                "retired": q.get("retired", False),
                "retire_reason": q.get("retire_reason"),
                "context": " ".join(q.get("context_tokens", []))[:80],
                "answer": q.get("correct", ""),
                "q_type": "",
                "domains": [],
            })

        summary = {
            "total": len(qs),
            "active": len(active),
            "retired": len(retired),
            "total_attempts": data.get("stats", {}).get("total_attempts", 0),
            "tiers": {str(k): v for k, v in sorted(tiers.items())},
            "retire_reasons": retire_reasons,
        }

        return {"questions": q_list, "summary": summary}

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
        print("Done.")


if __name__ == "__main__":
    main()
