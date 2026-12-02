"""Rebuild the optimal-pH leaderboard from the stored per-model result files.

Reads every results/ph/<version>/models/*.json and writes leaderboard.json and
leaderboard.csv under results/ph/<version>/. Pure aggregation: it never runs a model.

    python tools/make_ph_leaderboard.py --version v0.2.0

pH analogue of tools/make_leaderboard.py, bound to benchmark/ph_config.yaml (metric
names acc_within_1ph_*, by_ph_group breakdown, tolerance_ph). The temperature tool is
untouched, and no score is ever invented here: only completed 15-evaluation runs from
the official evaluator are listed.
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

from benchmark.ph_task import load_ph_config               # noqa: E402
from benchmark.scoring import rank_entries                  # noqa: E402

FLAT_METRICS = [
    "openplastic_score", "micro_soft", "paper_macro_soft", "group_macro_soft",
    "soft_top3", "pairwise_accuracy_exp_balanced", "pairwise_resolved_share",
    "activity_retention", "activity_regret_normalized",
    "micro_top1", "micro_top2", "micro_top3",
    "macro_top1", "macro_top2", "macro_top3", "top1_mae", "top1_rmse",
    "macro_top1_mae", "top2_min_mae", "top3_min_mae",
    "acc_within_1ph_top1", "acc_within_1ph_top3", "pairwise_accuracy",
    "interior_top1", "interior_top3",
    "train_seconds", "predict_seconds", "peak_memory_mb",
]

LEADERBOARD_METRICS = [
    "openplastic_score",
    "lift_over_prior", "skill_vs_prior",
    "micro_soft", "paper_macro_soft", "soft_top3",
    "pairwise_accuracy_exp_balanced",
    "micro_top1", "micro_top2", "micro_top3",
    "macro_top1", "macro_top2", "macro_top3",
    "top1_mae", "macro_top1_mae", "top1_rmse",
    "top2_min_mae", "top3_min_mae",
    "acc_within_1ph_top1", "acc_within_1ph_top3",
    "pairwise_accuracy", "activity_retention",
    "train_seconds", "predict_seconds",
]

METRIC_LABELS = {
    "openplastic_score": "OpenPlastic Score",
    "lift_over_prior": "vs. baseline (lift)",
    "skill_vs_prior": "Headroom captured",
    "micro_soft": "Micro soft accuracy",
    "paper_macro_soft": "Paper-macro soft accuracy",
    "group_macro_soft": "Group-macro soft accuracy",
    "soft_top3": "Soft top-3 accuracy",
    "pairwise_accuracy_exp_balanced": "Pairwise accuracy (experiment-balanced)",
    "pairwise_resolved_share": "Pairwise coverage (resolved share)",
    "activity_retention": "Activity retention",
    "activity_regret_normalized": "Activity regret (normalized)",
    "micro_top1": "Micro top-1 (legacy)",
    "micro_top2": "Micro top-2 (legacy)", "micro_top3": "Micro top-3 (legacy)",
    "macro_top1": "Macro top-1 (legacy)", "macro_top2": "Macro top-2 (legacy)",
    "macro_top3": "Macro top-3 (legacy)", "top1_mae": "Top-1 MAE",
    "macro_top1_mae": "Macro top-1 MAE", "top1_rmse": "Top-1 RMSE",
    "top2_min_mae": "Top-2 min MAE", "top3_min_mae": "Top-3 min MAE",
    "acc_within_1ph_top1": "Top-1 within 1.0 pH (legacy)",
    "acc_within_1ph_top3": "Top-3 within 1.0 pH (legacy)",
    "pairwise_accuracy": "Pairwise accuracy (score_ph diagnostic)",
    "train_seconds": "Train time", "predict_seconds": "Predict time",
}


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
        "implements_score_ph": sub.get("implements_score_ph", False),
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
    interior = (result.get("interior_only") or {}).get("metrics") or {}
    row["interior_top1"] = interior.get("micro_top1")
    row["interior_top3"] = interior.get("micro_top3")
    row["interior_n"] = (result.get("interior_only") or {}).get("n")
    row["macro_top1_per_group"] = result["per_repeat"][0].get("macro_top1_per_group", {})
    row["by_polymer"] = result.get("breakdown", {}).get("by_polymer", {})
    row["by_ph_group"] = result.get("breakdown", {}).get("by_ph_group", {})
    row["by_label_source"] = result.get("breakdown", {}).get("by_label_source", {})
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default=None)
    args = ap.parse_args()

    config = load_ph_config()
    # --version selects the RESULTS version (results/ph/<version>/models); the
    # dataset version stamped into the leaderboard comes from the result files
    # themselves, since a results directory can outlive its dataset version.
    version = args.version or config["results_version"]
    model_dir = ROOT / "results" / "ph" / version / "models"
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

    # Skill vs. the declared reference baseline ('par'): the polymer-only prior.
    # lift = score difference on the same folds; skill = lift as a share of the
    # headroom that remains above the reference. A missing reference (e.g. a future
    # version that drops the prior) leaves the columns null rather than inventing one.
    ref_id = config["leaderboard"].get("reference_submission")
    ref = next((e for e in entries if e["submission_id"] == ref_id), None)
    ref_score = ref["openplastic_score"] if ref else None
    for e in entries:
        if ref_score is None:
            e["lift_over_prior"] = None
            e["skill_vs_prior"] = None
        else:
            lift = round(e["openplastic_score"] - ref_score, 4)
            e["lift_over_prior"] = lift
            e["skill_vs_prior"] = (round(lift / (100.0 - ref_score), 4)
                                   if ref_score < 100.0 else None)

    weights = config["score"]["weights"]
    terms = " + ".join(f"{weights[k]:g}*{k}" for k in weights)
    formula = f"100 * ({terms})"
    sigma = config["score"].get("soft_sigma_ph")
    if sigma is not None:
        formula += (f"  |  Gaussian soft accuracy S = exp(-err^2 / (2*sigma^2)), "
                    f"sigma = {sigma:g} pH")

    boards: dict[str, Any] = {m: [
        {"rank": e["rank"], "submission_id": e["submission_id"],
         "submission_name": e["submission_name"], "value": e.get(m)}
        for e in rank_entries(entries, m, config) if e.get(m) is not None]
        for m in LEADERBOARD_METRICS}

    overall = rank_entries(entries, "openplastic_score", config)
    # The dataset/protocol identity is read from the evaluated files, not assumed:
    # every listed model must have run the same dataset and protocol version.
    dataset_versions = {e["dataset_version"] for e in entries}
    if len(dataset_versions) > 1:
        print(f"refusing to mix result files from datasets {sorted(dataset_versions)}",
              file=sys.stderr)
        return 2
    dataset_version = (next(iter(dataset_versions)) if entries
                       else config["dataset_version"])
    protocol_versions = {e["protocol_version"] for e in entries}
    if entries and protocol_versions != {config["protocol_version"]}:
        print(f"refusing to publish protocol {sorted(protocol_versions)} under the "
              f"current config ({config['protocol_version']})", file=sys.stderr)
        return 2
    out = {
        "task": "optimal_ph",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "results_version": version,
        "dataset_version": dataset_version,
        "protocol_version": config["protocol_version"],
        "score_definition": {
            "name": config["score"]["name"],
            "scale": config["score"]["scale"],
            "weights": weights,
            "soft_sigma_ph": sigma,
            "formula": formula,
        },
        "reference_model": None if ref is None else {
            "submission_id": ref["submission_id"],
            "submission_name": ref["submission_name"],
            "openplastic_score": ref_score,
            "by_ph_group": ref.get("by_ph_group", {}),
        },
        "skill_definition": None if ref is None else (
            "lift_over_prior = openplastic_score - reference score, on the same folds. "
            "skill_vs_prior = lift / (100 - reference score): the share of the headroom "
            "that remains above the polymer-only baseline that the model captures "
            "(100% would mean a perfect model). The reference is declared in "
            "benchmark/ph_config.yaml (leaderboard.reference_submission)."),
        "evaluation_protocol": {
            "split": config["evaluation"]["split"],
            "group_by": config["evaluation"]["group_by"],
            "n_repeats": config["evaluation"]["n_repeats"],
            "n_folds": config["evaluation"]["n_folds"],
            "tolerance": config["evaluation"]["tolerance_ph"],
            "tolerance_unit": "pH",
            "grid": config["task"]["ph_grid"],
            "aggregation": config["evaluation"]["aggregation"],
            "macro_groups": config["macro_groups"],
        },
        "tie_break": config["leaderboard"]["tie_break"],
        "metric_direction": {
            **{m: "desc" for m in config["leaderboard"]["descending_metrics"]},
            **{m: "asc" for m in config["leaderboard"]["ascending_metrics"]},
        },
        "metric_labels": METRIC_LABELS,
        "caveat": (
            "All benchmark data is public. These results show performance under a "
            "declared protocol; they are not blind-test results. Optimal-pH labels are "
            "reported or sweep-derived values, not true physical optima; 47% of the "
            "PAZY sweep optima are boundary maxima, where the true peak may lie "
            "outside the swept range."),
        "n_models": len(entries),
        "overall": overall,
        "leaderboards": boards,
        "skipped": [{"file": n, "reason": w} for n, w in skipped],
    }
    rdir = ROOT / "results" / "ph" / version
    rdir.mkdir(parents=True, exist_ok=True)
    (rdir / "leaderboard.json").write_text(json.dumps(out, indent=2))

    cols = (["rank", "submission_id", "submission_name", "model_version", "author",
             "affiliation", "dataset_version", "protocol_version", "evaluated_utc",
             "lift_over_prior", "skill_vs_prior"]
            + FLAT_METRICS)
    with open(rdir / "leaderboard.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for e in overall:
            w.writerow(e)

    if not entries:
        print(f"no evaluated pH models yet for {version}; wrote an empty leaderboard")
        for n, why in skipped:
            print(f"  skipped {n}: {why}")
        return 0

    print(f"{len(entries)} pH model(s), dataset {dataset_version} "
          f"(results {version}, reference: {ref_id or 'none declared'})\n")
    print(f"{'rank':>4}  {'model':<28} {'score':>6} {'vs base':>8} {'headrm':>7}  "
          f"{'m-soft':>6} {'pm-soft':>7} {'s-top3':>6} {'pair':>5}  {'MAE':>5}")
    for e in overall:
        lift = e.get("lift_over_prior")
        skill = e.get("skill_vs_prior")
        lift_s = f"{lift:>+8.2f}" if lift is not None else f"{'—':>8}"
        skill_s = f"{skill:>7.1%}" if skill is not None else f"{'—':>7}"
        pw = e.get("pairwise_accuracy_exp_balanced")
        pw_s = f"{pw:>5.3f}" if pw is not None else f"{'—':>5}"
        print(f"{e['rank']:>4}  {e['submission_name']:<28} "
              f"{e['openplastic_score']:>6.2f} {lift_s} {skill_s}  "
              f"{e['micro_soft']:>6.3f} {e['paper_macro_soft']:>7.3f} "
              f"{e['soft_top3']:>6.3f} {pw_s}  "
              f"{e['top1_mae']:>5.2f}")
    for n, why in skipped:
        print(f"  skipped {n}: {why}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
