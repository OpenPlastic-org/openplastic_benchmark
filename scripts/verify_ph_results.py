"""Check pH evaluation result files before they are published.

pH analogue of scripts/verify_results.py — re-verification, not trust: every file must be
well formed, must have run the full protocol, and must carry a score this script
recomputes from the metrics. Result files are self-describing (protocol_version inside),
and the verifier dispatches on that, so frozen archives keep verifying after a protocol
change:

  - ph_v0.4 files (results/ph/v0.3.0) against the soft-accuracy blend that produced
    them, with the ph_v0.4 weights pinned below (the protocol of record lives in git
    history and in the frozen archive's own evaluation block);
  - ph_v0.5 files against the measured-activity score (`ph_activity_score`:
    100 x paper-macro retention, recomputed from the stored macro_retention).

    python scripts/verify_ph_results.py --version v0.4.0
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmark.ph_task import (load_ph_config, ph_input_schema_identity,  # noqa: E402
                               ph_activity_score, ph_openplastic_score)

# The ph_v0.4 blend, frozen (score weights of configs/ph_config.yaml at protocol
# ph_v0.4; the ph_v0.4 results archive results/ph/v0.3.0 was published with them).
PH_V04_WEIGHTS = {"micro_soft": 0.40, "paper_macro_soft": 0.30, "soft_top3": 0.20,
                  "pairwise_accuracy_exp_balanced": 0.10}
PH_V04_REQUIRED = ["micro_soft", "paper_macro_soft", "soft_top3", "micro_top1",
                   "macro_top1", "micro_top3", "macro_top3", "top1_mae", "top1_rmse",
                   "pairwise_accuracy_exp_balanced", "openplastic_score"]
# ph_v0.5: measured-activity score + the pH-error diagnostics.
PH_V05_REQUIRED = ["macro_retention", "micro_retention", "n_scored", "mae", "rmse",
                   "r2", "pearson", "spearman", "openplastic_score"]


def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def verify_ph(path: Path, config: dict, protocol_version: str,
              results_version: str | None = None) -> list[str]:
    """Verify one pH result file under its own protocol version."""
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
    if (results_version == config["results_version"]
            or ev.get("results_version") == config["results_version"]):
        if ev.get("input_schema") != ph_input_schema_identity():
            problems.append("missing or mismatched buffer-free input schema identity")
    if ev.get("protocol_version") != protocol_version:
        problems.append(f"protocol {ev.get('protocol_version')} != {protocol_version} "
                        f"claimed by the file's own history")
    expected = config["evaluation"]["n_repeats"] * config["evaluation"]["n_folds"]
    if ev.get("evaluations_run") != expected:
        problems.append(f"ran {ev.get('evaluations_run')} evaluations, expected {expected}")
    if ev.get("split") != config["evaluation"]["split"]:
        problems.append(f"split '{ev.get('split')}' is not the official split")

    legacy = protocol_version == "ph_v0.4"
    for k in (PH_V04_REQUIRED if legacy else PH_V05_REQUIRED):
        v = m.get(k)
        if v is None or (isinstance(v, float) and math.isnan(v)):
            problems.append(f"metric '{k}' missing or NaN")

    if not problems:
        if legacy:
            for k in ("micro_top1", "micro_top2", "micro_top3",
                      "macro_top1", "macro_top2", "macro_top3",
                      "micro_soft", "paper_macro_soft", "soft_top3"):
                v = m.get(k)
                if _is_num(v) and not 0.0 <= v <= 1.0:
                    problems.append(f"{k} = {v} is not in [0, 1]")
            recomputed = ph_openplastic_score(m, PH_V04_WEIGHTS, scale=100.0)
        else:
            for k in ("mae", "rmse"):
                v = m.get(k)
                if _is_num(v) and v < 0:
                    problems.append(f"{k} = {v} is negative; errors cannot be")
            for k in ("macro_retention", "micro_retention"):
                v = m.get(k)
                if _is_num(v) and not 0.0 <= v <= 1.0 + 1e-9:
                    problems.append(f"{k} = {v} is not a retention fraction in [0, 1]")
            for k in ("pearson", "spearman"):
                v = m.get(k)
                if _is_num(v) and not -1.0 - 1e-9 <= v <= 1.0 + 1e-9:
                    problems.append(f"{k} = {v} is not a correlation in [-1, 1]")
            sc = config["score"]
            if sc.get("kind") != "activity_retention_macro":
                problems.append(f"config score kind {sc.get('kind')} is not the "
                                f"ph_v0.5 measured-activity score")
            recomputed = ph_activity_score(m, sc["scale"])
        if isinstance(recomputed, float) and math.isnan(recomputed):
            problems.append("score is undefined (a required metric is missing or NaN)")
        elif abs(recomputed - float(m["openplastic_score"])) > 1e-3:
            problems.append(f"score {m['openplastic_score']} does not match "
                            f"{recomputed} recomputed from the metrics")
    return problems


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
        try:
            r = json.loads(f.read_text())
            protocol = r["evaluation"].get("protocol_version")
        except Exception as exc:
            print(f"FAIL {f.name}")
            print(f"       unreadable: {exc}")
            bad += 1
            continue
        if protocol is None:
            print(f"FAIL {f.name}")
            print("       no protocol_version in the file's evaluation block")
            bad += 1
            continue
        problems = verify_ph(f, config, protocol, results_version=version)
        if problems:
            bad += 1
            print(f"FAIL {f.name}")
            for p in problems:
                print(f"       {p}")
        else:
            print(f"ok   {f.name}  [{protocol}]")
    print(f"\n{len(files) - bad}/{len(files)} pH result file(s) verified")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
