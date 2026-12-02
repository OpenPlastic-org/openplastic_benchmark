"""Check pH evaluation result files before they are published.

pH analogue of tools/verify_results.py — same re-verification (well formed, full
protocol, score recomputed from the metrics), bound to benchmark/ph_config.yaml and
results/ph/<version>/models/. The temperature verifier is imported, not duplicated.

    python tools/verify_ph_results.py --version v0.2.0
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmark.ph_task import load_ph_config, ph_openplastic_score  # noqa: E402
from tools.verify_results import verify                # noqa: E402  (generic checker)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default=None,
                    help="results version (default: config results_version)")
    args = ap.parse_args()
    config = load_ph_config()
    version = args.version or config["results_version"]
    files = sorted((ROOT / "results" / "ph" / version / "models").glob("*.json"))
    if not files:
        print(f"no pH result files for {version}", file=sys.stderr)
        return 1

    bad = 0
    for f in files:
        problems = verify(f, config, score_fn=ph_openplastic_score)
        if problems:
            bad += 1
            print(f"FAIL {f.name}")
            for p in problems:
                print(f"       {p}")
        else:
            print(f"ok   {f.name}")
    print(f"\n{len(files) - bad}/{len(files)} pH result file(s) verified")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
