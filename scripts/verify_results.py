"""Check evaluation result files before they are published.

Result files are produced by a job that runs untrusted model code, so nothing in them
is taken on trust. Every file must be well formed, must have run the full protocol, and
must carry a score that this script recomputes from the metrics rather than reads.

    python scripts/verify_results.py --version v1.0
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmark.scoring import load_config, openplastic_score  # noqa: E402

REQUIRED_METRICS = ["micro_top1", "micro_top2", "micro_top3",
                    "macro_top1", "macro_top2", "macro_top3",
                    "top1_mae", "top1_rmse", "openplastic_score"]


def verify(path: Path, config: dict, score_fn=None) -> list[str]:
    """Verify one result file against `config`.

    score_fn defaults to the generic temperature/`openplastic_score` blend; tasks with
    their own blend (pH since ph_v0.3) pass e.g. benchmark.ph_task.ph_openplastic_score,
    which has the same (metrics, weights, scale) signature.
    """
    problems: list[str] = []
    try:
        r = json.loads(path.read_text())
    except Exception as exc:
        return [f"unreadable: {exc}"]

    for section in ("submission", "evaluation", "metrics"):
        if section not in r:
            problems.append(f"missing section '{section}'")
    if problems:
        return problems

    ev, m = r["evaluation"], r["metrics"]
    expected = config["evaluation"]["n_repeats"] * config["evaluation"]["n_folds"]
    if ev.get("evaluations_run") != expected:
        problems.append(f"ran {ev.get('evaluations_run')} evaluations, expected {expected}")
    if ev.get("protocol_version") != config["protocol_version"]:
        problems.append(f"protocol {ev.get('protocol_version')} != "
                        f"{config['protocol_version']}")
    if ev.get("split") != config["evaluation"]["split"]:
        problems.append(f"split '{ev.get('split')}' is not the official split")

    for k in REQUIRED_METRICS:
        v = m.get(k)
        if v is None or (isinstance(v, float) and math.isnan(v)):
            problems.append(f"metric '{k}' missing or NaN")

    for k in ("micro_top1", "micro_top2", "micro_top3",
              "macro_top1", "macro_top2", "macro_top3"):
        v = m.get(k)
        if isinstance(v, (int, float)) and not 0.0 <= v <= 1.0:
            problems.append(f"{k} = {v} is not in [0, 1]")

    # Accuracies can only improve as k grows.
    for a, b in (("micro_top1", "micro_top2"), ("micro_top2", "micro_top3"),
                 ("macro_top1", "macro_top2"), ("macro_top2", "macro_top3")):
        if isinstance(m.get(a), float) and isinstance(m.get(b), float):
            if m[a] > m[b] + 1e-9:
                problems.append(f"{a} ({m[a]:.4f}) exceeds {b} ({m[b]:.4f})")

    if not problems:
        recomputed = (score_fn or openplastic_score)(
            m, config["score"]["weights"], config["score"]["scale"])
        if isinstance(recomputed, float) and math.isnan(recomputed):
            problems.append("score is undefined (a required weighted metric is "
                            "missing or NaN)")
        elif abs(recomputed - float(m["openplastic_score"])) > 1e-3:
            problems.append(f"score {m['openplastic_score']} does not match "
                            f"{recomputed} recomputed from the metrics")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default=None)
    args = ap.parse_args()
    config = load_config()
    version = args.version or config["dataset_version"]
    files = sorted((ROOT / "results" / version / "models").glob("*.json"))
    if not files:
        print(f"no result files for {version}", file=sys.stderr)
        return 1

    bad = 0
    for f in files:
        problems = verify(f, config)
        if problems:
            bad += 1
            print(f"FAIL {f.name}")
            for p in problems:
                print(f"       {p}")
        else:
            print(f"ok   {f.name}")
    print(f"\n{len(files) - bad}/{len(files)} result file(s) verified")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
