"""Rebuild the leaderboards from the stored per-model result files.

Reads every results/<version>/models/*.json and writes leaderboard.json and
leaderboard.csv. Pure aggregation: it never runs a model, so it is safe to run in a
trusted workflow with write access while evaluation runs untrusted and unprivileged.

    python scripts/make_leaderboard.py --version v1.0
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.leaderboard_selection import select_entries  # noqa: E402

from benchmark.scoring import leaderboard_metrics, load_config, rank_entries  # noqa: E402

FLAT_METRICS = [
    "openplastic_score", "micro_top1", "micro_top2", "micro_top3",
    "macro_top1", "macro_top2", "macro_top3", "top1_mae", "top1_rmse",
    "macro_top1_mae", "top2_min_mae", "top3_min_mae",
    "acc_within_10c_top1", "acc_within_10c_top3", "pairwise_accuracy",
    "train_seconds", "predict_seconds", "peak_memory_mb",
]


def flatten(result: dict[str, Any]) -> dict[str, Any]:
    sub, ev, m = result["submission"], result["evaluation"], result["metrics"]
    row: dict[str, Any] = {
        "submission_id": sub["directory"],
        "submission_name": sub["name"],
        "model_version": sub.get("version"),
        "author": sub.get("author"),
        "affiliation": sub.get("affiliation"),
        "description": sub.get("description"),
        "github_url": sub.get("github_url"),
        "publication_url": sub.get("publication_url"),
        "license": sub.get("license"),
        "external_data": sub.get("external_data", []),
        "pretrained_models": sub.get("pretrained_models", []),
        "implements_score_temperature": sub.get("implements_score_temperature", False),
        "dataset_version": ev["dataset_version"],
        "protocol_version": ev["protocol_version"],
        "split": ev["split"],
        "evaluations_run": ev["evaluations_run"],
        "evaluated_utc": ev["evaluated_utc"],
        "evaluator_commit": ev.get("evaluator_commit"),
        "dataset_sha256": ev.get("dataset_sha256"),
        "status": ev.get("status", "completed"),
        "n_samples_per_repeat": m.get("n_samples_per_repeat"),
    }
    for k in FLAT_METRICS:
        row[k] = m.get(k)
        if f"{k}_sd" in m:
            row[f"{k}_sd"] = m[f"{k}_sd"]
    row["macro_top1_per_group"] = result["per_repeat"][0].get("macro_top1_per_group", {})
    row["by_polymer"] = result.get("breakdown", {}).get("by_polymer", {})
    row["by_temperature_group"] = result.get("breakdown", {}).get("by_temperature_group", {})
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default=None,
                    help="results version (results/<version>/models)")
    ap.add_argument("--dataset-version", default=None,
                    help="dataset version stamped into the leaderboard "
                         "(default: the version declared by the result files)")
    args = ap.parse_args()

    config = load_config()
    version = args.version or config["dataset_version"]
    model_dir = ROOT / "results" / version / "models"
    files = sorted(model_dir.glob("*.json")) if model_dir.exists() else []
    entries, skipped = [], []
    for f in files:
        try:
            result = json.loads(f.read_text())
            if result["evaluation"].get("status") != "completed":
                skipped.append((f.name, "status is not 'completed'"))
                continue
            if result["evaluation"]["evaluations_run"] < (
                    config["evaluation"]["n_repeats"] * config["evaluation"]["n_folds"]):
                skipped.append((f.name, "partial run (fewer than 15 evaluations)"))
                continue
            entries.append(flatten(result))
        except Exception as exc:
            skipped.append((f.name, str(exc)))

    entries = select_entries(entries, 'temperature', version)

    # A results directory can outlive its dataset version (the unified release
    # re-uses the master dataset v0.0.1). Trust the version declared by the result
    # files unless the caller pins it explicitly.
    dataset_version = args.dataset_version or version
    declared = {e["dataset_version"] for e in entries if e.get("dataset_version")}
    if args.dataset_version is None and declared:
        if len(declared) > 1:
            raise SystemExit(
                f"result files declare conflicting dataset versions: {sorted(declared)}")
        dataset_version = declared.pop()

    boards: dict[str, Any] = {m: [
        {"rank": e["rank"], "submission_id": e["submission_id"],
         "submission_name": e["submission_name"], "value": e.get(m)}
        for e in rank_entries(entries, m, config) if e.get(m) is not None]
        for m in leaderboard_metrics(config)}

    overall = rank_entries(entries, "openplastic_score", config)
    out = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "results_version": version,
        "dataset_version": dataset_version,
        "protocol_version": config["protocol_version"],
        "score_definition": {
            "name": config["score"]["name"],
            "scale": config["score"]["scale"],
            "weights": config["score"]["weights"],
            "formula": ("100 * (0.30*micro_top1 + 0.15*micro_top2 + 0.15*micro_top3 "
                        "+ 0.20*macro_top1 + 0.10*macro_top2 + 0.10*macro_top3)"),
        },
        "evaluation_protocol": {
            "split": config["evaluation"]["split"],
            "group_by": config["evaluation"]["group_by"],
            "n_repeats": config["evaluation"]["n_repeats"],
            "n_folds": config["evaluation"]["n_folds"],
            "tolerance_c": config["evaluation"]["tolerance_c"],
            "aggregation": config["evaluation"]["aggregation"],
            "macro_groups": config["macro_groups"],
        },
        "tie_break": config["leaderboard"]["tie_break"],
        # Direction per metric, so a viewer can sort without hardcoding which way is better.
        "metric_direction": {
            **{m: "desc" for m in config["leaderboard"]["descending_metrics"]},
            **{m: "asc" for m in config["leaderboard"]["ascending_metrics"]},
        },
        "metric_labels": {
            "openplastic_score": "OpenPlastic Score", "micro_top1": "Micro top-1",
            "micro_top2": "Micro top-2", "micro_top3": "Micro top-3",
            "macro_top1": "Macro top-1", "macro_top2": "Macro top-2",
            "macro_top3": "Macro top-3", "top1_mae": "Top-1 MAE",
            "macro_top1_mae": "Macro top-1 MAE", "top1_rmse": "Top-1 RMSE",
            "top2_min_mae": "Top-2 min MAE", "top3_min_mae": "Top-3 min MAE",
            "acc_within_10c_top1": "Top-1 within 10 C",
            "acc_within_10c_top3": "Top-3 within 10 C",
            "pairwise_accuracy": "Pairwise accuracy (diagnostic)",
            "train_seconds": "Train time", "predict_seconds": "Predict time",
        },
        "caveat": ("All benchmark data is public. These results show performance under a "
                   "declared protocol; they are not blind-test results."),
        "n_models": len(entries),
        "overall": overall,
        "leaderboards": boards,
        "skipped": [{"file": n, "reason": w} for n, w in skipped],
    }
    rdir = ROOT / "results" / version
    (rdir / "leaderboard.json").write_text(json.dumps(out, indent=2))

    cols = (["rank", "submission_id", "submission_name", "model_version", "author",
             "affiliation", "dataset_version", "protocol_version", "evaluated_utc"]
            + FLAT_METRICS)
    with open(rdir / "leaderboard.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for e in overall:
            w.writerow(e)

    if not entries:
        print(f"no evaluated models yet for {version}; wrote an empty leaderboard")
        for n, why in skipped:
            print(f"  skipped {n}: {why}")
        return 0

    print(f"{len(entries)} model(s), dataset {dataset_version} (results {version})\n")
    print(f"{'rank':>4}  {'model':<28} {'score':>6}  {'mi1':>5} {'mi3':>5}  "
          f"{'ma1':>5} {'ma3':>5}  {'MAE':>5}")
    for e in overall:
        print(f"{e['rank']:>4}  {e['submission_name']:<28} "
              f"{e['openplastic_score']:>6.2f}  {e['micro_top1']:>5.3f} "
              f"{e['micro_top3']:>5.3f}  {e['macro_top1']:>5.3f} {e['macro_top3']:>5.3f}  "
              f"{e['top1_mae']:>5.2f}")
    for n, why in skipped:
        print(f"  skipped {n}: {why}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
