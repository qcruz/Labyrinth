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
import subprocess
import argparse
from datetime import datetime

# ── Configuration ──
GENTRAIN_REFRESH_INTERVAL = 5   # Refresh GenTrain DB every N cycles
GENTRAIN_FETCH_COUNT = 30       # Passages to fetch each refresh
PAUSE_BETWEEN_CYCLES = 5        # Seconds to pause between cycles (cool-down)
if __package__:
    from .transfer_kpi import INTERVAL
else:
    from transfer_kpi import INTERVAL

_TRAIN_EXTRA_ARGS = []  # Set by main() from --only flag
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
from pathlib import Path
STOP_REQUEST = Path(PROJECT_ROOT) / "checkpoints" / ".stop_after_cycle"
TRAIN_SCRIPT = os.path.join(PROJECT_ROOT, "scripts", "train_incremental.py")
FETCH_SCRIPT = os.path.join(PROJECT_ROOT, "scripts", "fetch_general_train.py")
LOG_DIR = os.path.join(PROJECT_ROOT, "logs")
LOG_FILE = os.path.join(LOG_DIR, "auto_train.log")


def log(msg, also_print=True):
    """Log message to file and optionally print."""
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    if also_print:
        print(line, flush=True)
        # Dashboard redirects stdout to this same file.
        try:
            if os.path.samestat(os.fstat(sys.stdout.fileno()), os.stat(LOG_FILE)):
                return
        except (OSError, AttributeError):
            pass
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
    if args.no_sandbox:
        os.environ["LABYRINTH_SKIP_SNAPSHOT"] = "1"
    log(f"  Online sandbox and TextProd retest every {INTERVAL} epochs inside the training block")
    log(f"  Log file: {LOG_FILE}")

    if args.dry_run:
        log("DRY RUN — would execute:")
        log(f"  1. {sys.executable} -u {TRAIN_SCRIPT}")
        log(f"  2. (every {gentrain_interval} cycles) {sys.executable} -u {FETCH_SCRIPT} --rotate --count {GENTRAIN_FETCH_COUNT}")
        return

    cycle_num = 0
    cycle_times = []
    total_start = time.time()

    try:
        while True:
            if STOP_REQUEST.exists():
                log("Stop requested by dashboard. Training block complete.")
                break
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
    sys.path.insert(0, PROJECT_ROOT)
    from src.utils.run_io import exclusive_run
    with exclusive_run(os.path.join(PROJECT_ROOT, "checkpoints", ".auto_train.lock")):
        from uuid import uuid4
        from src.utils.run_io import atomic_output
        session = os.environ['SUMMERTALK_SESSION'] = uuid4().hex
        marker = STOP_REQUEST.with_name('.dashboard-session')
        with atomic_output(marker) as f:
            f.write(session)
        STOP_REQUEST.unlink(missing_ok=True)
        try:
            main()
        finally:
            marker.unlink(missing_ok=True)
            STOP_REQUEST.unlink(missing_ok=True)
