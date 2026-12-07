"""Run the lightweight baselines for every task on the unified dataset.

    .venv/bin/python scripts/run_all.py
    .venv/bin/python scripts/run_all.py --tasks temperature ph

Each task runs in its own process through ``scripts/run.py``: a task failure aborts the
sequence, is recorded as a failed run, and never updates ``runs/latest.json``. After a
successful pass the registry is re-read and the tracked/legacy counts are printed so a
regression in the 51 historical runs would be visible immediately.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASKS = ("temperature", "ph", "degradation")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    args = parser.parse_args()

    started = []
    for task in args.tasks:
        print(f"\n=== {task} ===", flush=True)
        result = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "run.py"), "--task", task],
            cwd=ROOT,
        )
        if result.returncode != 0:
            print(f"\n{task} failed with exit code {result.returncode}; "
                  f"stopping before the remaining tasks.", file=sys.stderr)
            return result.returncode
        started.append(task)

    registry = json.loads((ROOT / "runs" / "registry.json").read_text())
    latest = json.loads((ROOT / "runs" / "latest.json").read_text())
    legacy = [entry for entry in registry["runs"] if entry.get("legacy")]
    tracked = [entry for entry in registry["runs"] if not entry.get("legacy")]
    print("\n=== registry ===")
    print(f"tracked runs: {len(tracked)}  legacy runs: {len(legacy)}")
    for task in started:
        entry = latest["latest"].get(task, {})
        print(f"{task:12s} latest: {entry.get('run_id')} "
              f"{entry.get('metrics')}")
    if len(legacy) != 51:
        print(f"ERROR: expected 51 preserved legacy runs, found {len(legacy)}",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
