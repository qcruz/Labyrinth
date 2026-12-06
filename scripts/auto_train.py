#!/usr/bin/env python3
"""Autonomous training loop — runs train_incremental.py repeatedly.

Cycle: train 5 epochs → sleepstate (built into train script) →
       occasionally refresh GenTrain DB → repeat.

Usage:
    python3 -u scripts/auto_train.py              # Run indefinitely
    python3 -u scripts/auto_train.py --cycles 10  # Run 10 cycles then stop
    python3 -u scripts/auto_train.py --dry-run     # Show what would run

Stops gracefully on Ctrl+C or if a training cycle fails.
GenTrain DB refresh runs every GENTRAIN_REFRESH_INTERVAL cycles.
"""

import sys
import os
import time
import json
import subprocess
import argparse
from datetime import datetime

# ── Configuration ──
GENTRAIN_REFRESH_INTERVAL = 5   # Refresh GenTrain DB every N cycles
GENTRAIN_FETCH_COUNT = 30       # Passages to fetch each refresh
PAUSE_BETWEEN_CYCLES = 5        # Seconds to pause between cycles (cool-down)
SANDBOX_EPOCH_INTERVAL = 50     # Run sandbox snapshot every N epochs
SANDBOX_BASE_STEPS = 100        # Starting action steps for sandbox
SANDBOX_STEP_INCREMENT = 25     # Increase steps by this each snapshot

_TRAIN_EXTRA_ARGS = []  # Set by main() from --only flag
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_SCRIPT = os.path.join(PROJECT_ROOT, "scripts", "train_incremental.py")
FETCH_SCRIPT = os.path.join(PROJECT_ROOT, "scripts", "fetch_general_train.py")
SANDBOX_SCRIPT = os.path.join(PROJECT_ROOT, "scripts", "run_sandbox_snapshot.py")
LOG_DIR = os.path.join(PROJECT_ROOT, "logs")
LOG_FILE = os.path.join(LOG_DIR, "auto_train.log")


def log(msg, also_print=True):
    """Log message to file and optionally print."""
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    if also_print:
        print(line, flush=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    with open(LOG_FILE, "a") as f:
        f.write(line + "\n")


def run_training_cycle():
    """Run one training cycle (5 epochs + sleepstate).
    Returns: 'ok', 'failed', or 'max_epoch_reached'.
    """
    log("Starting training cycle...")
    cmd = [sys.executable, "-u", TRAIN_SCRIPT] + _TRAIN_EXTRA_ARGS
    result = subprocess.run(
        cmd,
        cwd=PROJECT_ROOT,
        capture_output=False,  # Let output flow to terminal
        text=True,
    )
    if result.returncode == 0:
        return "ok"
    elif result.returncode == 2:
        return "max_epoch_reached"
    else:
        return "failed"


def get_current_epoch():
    """Read current epoch from training history."""
    history_path = os.path.join(PROJECT_ROOT, "checkpoints", "training_history.json")
    if not os.path.exists(history_path):
        return 0
    try:
        with open(history_path) as f:
            history = json.load(f)
        return history[-1]["epoch"] if history else 0
    except (json.JSONDecodeError, KeyError, IndexError):
        return 0


def get_sandbox_session_count():
    """Count existing sandbox snapshots to calculate step progression."""
    index_path = os.path.join(PROJECT_ROOT, "data", "sandbox_snapshots", "index.json")
    if not os.path.exists(index_path):
        return 0
    try:
        with open(index_path) as f:
            return len(json.load(f))
    except (json.JSONDecodeError, IOError):
        return 0


def run_sandbox_snapshot(epoch):
    """Run a sandbox snapshot with progressively increasing steps."""
    session_num = get_sandbox_session_count()
    steps = SANDBOX_BASE_STEPS + session_num * SANDBOX_STEP_INCREMENT
    log(f"Running sandbox snapshot #{session_num + 1} at epoch {epoch} ({steps} steps)...")
    result = subprocess.run(
        [sys.executable, "-u", SANDBOX_SCRIPT, "--steps", str(steps)],
        cwd=PROJECT_ROOT,
        capture_output=False,
        text=True,
    )
    if result.returncode == 0:
        log(f"Sandbox snapshot complete ({steps} steps).")
    else:
        log(f"Sandbox snapshot failed (exit {result.returncode}) — continuing anyway.")
    return result.returncode == 0


def run_gentrain_refresh():
    """Refresh GenTrain DB — rotate stale passages and fetch new ones."""
    log(f"Refreshing GenTrain DB (rotate + fetch {GENTRAIN_FETCH_COUNT} new)...")
    result = subprocess.run(
        [sys.executable, "-u", FETCH_SCRIPT,
         "--rotate", "--count", str(GENTRAIN_FETCH_COUNT)],
        cwd=PROJECT_ROOT,
        capture_output=False,
        text=True,
    )
    if result.returncode == 0:
        log("GenTrain DB refresh complete.")
    else:
        log(f"GenTrain DB refresh failed (exit {result.returncode}) — continuing anyway.")
    return result.returncode == 0


def print_summary(cycle_num, total_time, cycle_times):
    """Print running summary."""
    avg_time = sum(cycle_times) / len(cycle_times) if cycle_times else 0
    log(f"\n{'='*60}")
    log(f"  Auto-train summary after cycle {cycle_num}")
    log(f"  Total time: {total_time/60:.1f} min")
    log(f"  Avg cycle time: {avg_time/60:.1f} min")
    log(f"  Cycles completed: {len(cycle_times)}")
    if cycle_times:
        log(f"  Last cycle: {cycle_times[-1]/60:.1f} min")
    log(f"{'='*60}\n")


def main():
    parser = argparse.ArgumentParser(description="Autonomous training loop")
    parser.add_argument("--cycles", type=int, default=0,
                        help="Max cycles to run (0 = indefinite)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show what would run without executing")
    parser.add_argument("--gentrain-interval", type=int,
                        default=GENTRAIN_REFRESH_INTERVAL,
                        help=f"Refresh GenTrain DB every N cycles (default: {GENTRAIN_REFRESH_INTERVAL})")
    parser.add_argument("--no-gentrain", action="store_true",
                        help="Skip GenTrain DB refreshes")
    parser.add_argument("--no-sandbox", action="store_true",
                        help="Skip periodic sandbox snapshots")
    parser.add_argument("--only", type=str, default="",
                        help="Comma-separated domain groups to train (passed to train_incremental.py)")
    parser.add_argument("--max-epoch", type=int, default=0,
                        help="Stop training at this absolute epoch (passed to train_incremental.py)")
    args = parser.parse_args()

    global _TRAIN_EXTRA_ARGS
    _TRAIN_EXTRA_ARGS = []
    if args.only:
        _TRAIN_EXTRA_ARGS += ["--only", args.only]
    if args.max_epoch > 0:
        _TRAIN_EXTRA_ARGS += ["--max-epoch", str(args.max_epoch)]
    gentrain_interval = args.gentrain_interval

    log(f"Auto-train starting — {'indefinite' if args.cycles == 0 else f'{args.cycles} cycles'}")
    log(f"  Train script: {TRAIN_SCRIPT}")
    log(f"  GenTrain refresh: every {gentrain_interval} cycles ({GENTRAIN_FETCH_COUNT} passages)" if not args.no_gentrain else "  GenTrain refresh: disabled")
    log(f"  Sandbox snapshots: every {SANDBOX_EPOCH_INTERVAL} epochs (base={SANDBOX_BASE_STEPS} steps, +{SANDBOX_STEP_INCREMENT}/session)" if not args.no_sandbox else "  Sandbox snapshots: disabled")
    log(f"  Log file: {LOG_FILE}")

    if args.dry_run:
        log("DRY RUN — would execute:")
        log(f"  1. {sys.executable} -u {TRAIN_SCRIPT}")
        log(f"  2. (every {gentrain_interval} cycles) {sys.executable} -u {FETCH_SCRIPT} --rotate --count {GENTRAIN_FETCH_COUNT}")
        return

    cycle_num = 0
    cycle_times = []
    total_start = time.time()
    _last_sandbox_epoch = 0  # Track last sandbox epoch to avoid duplicates

    try:
        while True:
            cycle_num += 1
            if args.cycles > 0 and cycle_num > args.cycles:
                log(f"Reached {args.cycles} cycles — stopping.")
                break

            log(f"\n{'─'*60}")
            log(f"  CYCLE {cycle_num}" + (f" / {args.cycles}" if args.cycles > 0 else ""))
            log(f"{'─'*60}")

            cycle_start = time.time()

            # GenTrain refresh (before training, so new questions are available)
            if not args.no_gentrain and cycle_num > 1 and (cycle_num - 1) % gentrain_interval == 0:
                run_gentrain_refresh()

            # Training cycle
            result = run_training_cycle()
            cycle_time = time.time() - cycle_start
            cycle_times.append(cycle_time)

            if result == "max_epoch_reached":
                log(f"Max epoch reached — stopping auto-train.")
                break
            if result == "failed":
                log(f"Training cycle {cycle_num} FAILED — stopping auto-train.")
                break

            log(f"Cycle {cycle_num} complete in {cycle_time/60:.1f} min")

            # Sandbox snapshot every N epochs
            if not args.no_sandbox:
                current_epoch = get_current_epoch()
                if current_epoch > 0 and current_epoch % SANDBOX_EPOCH_INTERVAL < 10:
                    # Within 10 epochs of a multiple of 50 — check if we already
                    # snapshotted at this epoch range
                    last_snap_epoch = _last_sandbox_epoch
                    if current_epoch - last_snap_epoch >= SANDBOX_EPOCH_INTERVAL:
                        run_sandbox_snapshot(current_epoch)
                        _last_sandbox_epoch = current_epoch

            print_summary(cycle_num, time.time() - total_start, cycle_times)

            # Brief pause between cycles
            if PAUSE_BETWEEN_CYCLES > 0:
                time.sleep(PAUSE_BETWEEN_CYCLES)

    except KeyboardInterrupt:
        log(f"\nInterrupted by user after cycle {cycle_num}")

    total_time = time.time() - total_start
    log(f"\nAuto-train finished: {len(cycle_times)} cycles in {total_time/60:.1f} min")
    if cycle_times:
        log(f"Average cycle time: {sum(cycle_times)/len(cycle_times)/60:.1f} min")


if __name__ == "__main__":
    main()
