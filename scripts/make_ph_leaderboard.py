"""Rebuild the optimal-pH leaderboard from the stored per-model result files.

Reads every results/ph/<version>/models/*.json and writes leaderboard.json and
leaderboard.csv under results/ph/<version>/. Pure aggregation: it never runs a model.

    python scripts/make_ph_leaderboard.py --version v0.0.14

pH analogue of scripts/make_leaderboard.py, bound to configs/ph_config.yaml (the
ph_v0.5 measured-activity score, retention breakdowns, prediction contract). The
temperature tool is untouched, and no score is ever invented here: only completed
15-evaluation runs from the official evaluator are listed.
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

from benchmark.ph_task import load_ph_config, ph_input_schema_identity               # noqa: E402
from benchmark.scoring import rank_entries                  # noqa: E402

FLAT_METRICS = [
    "openplastic_score", "macro_retention", "micro_retention", "n_scored",
    "macro_retention_sd_papers",
    "mae", "rmse", "balanced_mae",
    "r2", "pearson", "spearman",
    "train_seconds", "predict_seconds", "peak_memory_mb",
]

LEADERBOARD_METRICS = [
    "openplastic_score",
    "lift_over_prior", "skill_vs_prior",
    "macro_retention", "micro_retention",
    "mae", "rmse", "balanced_mae", "r2", "pearson", "spearman",
    "train_seconds", "predict_seconds",
]

METRIC_LABELS = {
    "openplastic_score": "OpenPlastic Score",
    "lift_over_prior": "vs. baseline (lift)",
    "skill_vs_prior": "Headroom captured",
    "macro_retention": "Retention (paper-macro)",
    "micro_retention": "Retention (micro)",
    "mae": "MAE (pH)",
    "rmse": "RMSE (pH)",
    "balanced_mae": "Balanced MAE (pH)",
    "r2": "R2",
    "pearson": "Pearson correlation",
    "spearman": "Spearman correlation",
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
    row["interior_mae"] = interior.get("mae")
    row["interior_rmse"] = interior.get("rmse")
    row["interior_n"] = (result.get("interior_only") or {}).get("n")
    row["retention_per_paper"] = result["per_repeat"][0].get("retention_per_paper", {})
    row["retention_per_label_source"] = result["per_repeat"][0].get(
        "retention_per_label_source", {})
    row["balanced_mae_per_group"] = result["per_repeat"][0].get(
        "balanced_mae_per_group", {})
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
    schema_ids = set()
    for f in files:
        try:
            result = json.loads(f.read_text())
            if (version == config["results_version"]
                    and result["evaluation"].get("input_schema") != ph_input_schema_identity()):
                raise ValueError("missing or mismatched buffer-free input schema identity")
            if result["evaluation"].get("status") != "completed":
                skipped.append((f.name, "status is not 'completed'"))
                continue
            if result["evaluation"]["evaluations_run"] < (
                    config["evaluation"]["n_repeats"] * config["evaluation"]["n_folds"]):
                skipped.append((f.name, "partial run (fewer than 15 evaluations)"))
                continue
            entries.append(flatten(result))
            schema = result["evaluation"].get("input_schema")
            schema_ids.add(json.dumps(schema, sort_keys=True) if schema is not None else None)
        except Exception as exc:
            skipped.append((f.name, str(exc)))

    entries = select_entries(entries, 'optimal_ph', version)

    # Stamp the input-schema identity declared by the result files. Archived boards
    # scored before the buffer-free schema legitimately declare no identity.
    schema_key = (next(iter(schema_ids))
                  if len(schema_ids) == 1 and None not in schema_ids else None)
    board_schema = json.loads(schema_key) if schema_key else None
    if board_schema is None and version == config["results_version"]:
        board_schema = ph_input_schema_identity()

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

    sc = config["score"]
    formula = (f"100 * mean over scoreable papers of mean retention   "
               f"[retention_i = A_i(snap(pred_i)) / max(A_i) on record i's own "
               f"measured curve; higher is better; 100 = always names the measured "
               f"peak]")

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
        "input_schema": board_schema,
        "dataset_version": dataset_version,
        "protocol_version": config["protocol_version"],
        "score_definition": {
            "name": sc["name"],
            "scale": sc["scale"],
            "kind": sc["kind"],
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
            "configs/ph_config.yaml (leaderboard.reference_submission)."),
        "evaluation_protocol": {
            "split": config["evaluation"]["split"],
            "group_by": config["evaluation"]["group_by"],
            "n_repeats": config["evaluation"]["n_repeats"],
            "n_folds": config["evaluation"]["n_folds"],
            "prediction": config["task"]["prediction"],
            "n_recommendations": config["task"]["n_recommendations"],
            "aggregation": config["evaluation"]["aggregation"],
            "activity": config["activity"],
            "balanced_groups": config["macro_groups"],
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
          f"{'ret-m':>6} {'MAE':>5} {'RMSE':>5} {'R2':>6}")
    for e in overall:
        lift = e.get("lift_over_prior")
        skill = e.get("skill_vs_prior")
        lift_s = f"{lift:>+8.2f}" if lift is not None else f"{'—':>8}"
        skill_s = f"{skill:>7.1%}" if skill is not None else f"{'—':>7}"
        print(f"{e['rank']:>4}  {e['submission_name']:<28} "
              f"{e['openplastic_score']:>6.2f} {lift_s} {skill_s}  "
              f"{e['micro_retention']:>6.3f} {e['mae']:>5.2f} {e['rmse']:>5.2f} "
              f"{e['r2']:>6.3f}")
    for n, why in skipped:
        print(f"  skipped {n}: {why}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
