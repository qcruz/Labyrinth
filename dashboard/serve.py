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
SANDBOX_SCRIPT = os.path.join(ROOT, "scripts", "run_sandbox_dashboard.py")
SANDBOX_LOG = os.path.join(ROOT, "logs", "sandbox_live.jsonl")

# Global process handles
_autotrain_proc = None
_sandbox_proc = None


def _is_running():
    global _autotrain_proc
    if _autotrain_proc is None:
        return False
    poll = _autotrain_proc.poll()
    if poll is not None:
        _autotrain_proc = None
        return False
    return True


def _start_autotrain(max_epoch=0, only=""):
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
    global _sandbox_proc
    if _is_sandbox_running():
        return {"ok": False, "error": "Sandbox already running"}
    # Stop training first if running
    if _is_running():
        _stop_autotrain()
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
    ckpt_path = os.path.join(ROOT, "checkpoints", "incremental_v43_ctx_only.pt")
    if not os.path.exists(ckpt_path):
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
        before_edges = len(wm._edges)
        wm.forget_pressure = 1.0
        wm.forget_target_edges = 100000
        wm.forget_target_nodes = 20000
        stats = wm.sleepstate(consolidate=True, decompose=True,
                              recompose=True, forget=True,
                              forget_chance=1.0, verbose=False)
        after_nodes = len(wm.vocab)
        after_edges = len(wm._edges)
        ckpt["wm_state"] = wm.state_dict()
        torch.save(ckpt, ckpt_path)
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
        if self.path.startswith("/data"):
            self._json_response(self._read_history())
        elif self.path.startswith("/status"):
            self._json_response({"running": _is_running(),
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
        elif self.path.startswith("/sandbox/start"):
            from urllib.parse import urlparse, parse_qs
            qs = parse_qs(urlparse(self.path).query)
            rounds = int(qs["rounds"][0]) if "rounds" in qs else 20
            greedy = qs.get("greedy", ["0"])[0] == "1"
            self._json_response(_start_sandbox(rounds=rounds, greedy=greedy))
        elif self.path.startswith("/sandbox/stop"):
            self._json_response(_stop_sandbox())
        elif self.path.startswith("/sandbox/data"):
            self._json_response(_read_sandbox_data())
        else:
            super().do_GET()

    def do_POST(self):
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
                existing.update(config)
                with open(config_path, "w") as f:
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
        ckpt_path = os.path.join(ROOT, "checkpoints", "incremental_v43_ctx_only.pt")

        # Read feed config
        config_path = os.path.join(ROOT, "dashboard", "config.json")
        feed_config = {}
        if os.path.exists(config_path):
            try:
                with open(config_path) as f:
                    feed_config = json.load(f).get("wm_feed_sources", {})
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
            "corpus_sources": corpus_sources,
        }

        if not os.path.exists(ckpt_path):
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
        nodes = len(wm_state.get("node_embedding", vocab))  # fallback to vocab len
        edges = len(edges_dict)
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
        ckpt_path = os.path.join(ROOT, "checkpoints", "incremental_v43_ctx_only.pt")
        if not os.path.exists(ckpt_path):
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
                "q_type": q.get("q_type", ""),
                "source": q.get("source", ""),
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
        if _is_running():
            print("\nStopping autotrain...")
            _stop_autotrain()
        print("Done.")


if __name__ == "__main__":
    main()
