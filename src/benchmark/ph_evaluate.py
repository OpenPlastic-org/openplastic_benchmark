"""Run a pH submission through the optimal-pH protocol.

    python -m benchmark.ph_evaluate --model src/models/ph_baseline_prior

Same protocol shape as the temperature evaluator (benchmark/evaluate.py): for each of
n_repeats x n_folds evaluations, hold out a set of papers, train on everything else
from BOTH pH datasets, predict for the held-out optimal-pH records, keep the
predictions. Out-of-fold predictions are pooled within a repeat, metrics are computed
on the pooled predictions, and per-repeat metrics are averaged across repeats.

ph_v0.5 contract: the model returns ONE continuous optimal-pH value per record; the
evaluator applies no rounding and no grid. Scoring is by MEASURED ACTIVITY: each
prediction is snapped to the nearest measured pH of its record's own activity-vs-pH
curve and scored by the fraction of the measured peak activity it retains, averaged
paper-balanced (100 x mean over papers of per-paper mean retention). pH-error metrics
(MAE, RMSE, R2, ...) are computed on all records and reported as diagnostics. This is
a separate runner (not a --task flag) so the frozen temperature evaluator is never
touched; both share benchmark/metrics and benchmark/splits. The model only ever
receives training records and label-free prediction samples - the measured curves are
evaluator-side provenance and never enter training.
"""
from __future__ import annotations

import argparse
import json
import platform
import resource
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from benchmark import metrics as M
from benchmark.ph_task import (PH_OUTCOME_FIELDS, build_ph_curves,
                               training_view, ph_input_schema_identity,
                               compute_ph_activity_metrics,
                               compute_ph_regression_metrics, load_ph_config,
                               load_ph_dataset, load_ph_splits, ph_activity_score,
                               to_prediction_sample, validate_ph_continuous_prediction)
from benchmark.splits import check_no_leakage, iter_folds, partition
from benchmark.validation import (ValidationError, load_model_module,
                                  validate_metadata, validate_sample_is_clean,
                                  validate_structure)

ROOT = Path(__file__).resolve().parents[2]


def peak_memory_mb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports kilobytes, macOS bytes.
    return usage / (1024 * 1024) if sys.platform == "darwin" else usage / 1024


def git_commit(path: Path) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


def evaluate_ph_model(model_dir: Path, dataset_version: str, split_name: str,
                      config: dict[str, Any], limit_folds: int | None = None,
                      verbose: bool = True) -> dict[str, Any]:
    validate_structure(model_dir)
    meta = validate_metadata(model_dir)
    module = load_model_module(model_dir)

    data = load_ph_dataset(dataset_version, ROOT)
    splits = load_ph_splits(dataset_version, split_name, ROOT)
    task, ev = config["task"], config["evaluation"]
    pred_cfg = task["prediction"]
    ph_min, ph_max = float(pred_cfg["ph_min"]), float(pred_cfg["ph_max"])
    groups = config["macro_groups"]
    # Measured activity-vs-pH curves, keyed by record id (evaluator-side provenance
    # from the dataset's own artifacts; the model never sees them).
    curves = build_ph_curves(data)
    sc = config["score"]
    score_scale = float(sc["scale"])

    per_repeat_rows: dict[int, list[dict[str, Any]]] = {}
    train_times: list[float] = []
    predict_times: list[float] = []
    n_done = 0

    for repeat, fold, test_papers in iter_folds(splits):
        if limit_folds is not None and n_done >= limit_folds:
            break
        n_done += 1

        train_opt, test_opt = partition(data.optimal, test_papers)
        train_pair, _ = partition(data.pairs, test_papers)
        if not test_opt:
            continue
        # Enforced every fold, not assumed: this is the benchmark's core guarantee.
        check_no_leakage(train_opt, train_pair, test_opt)

        t0 = time.perf_counter()
        model = module.train(training_view(train_opt), training_view(train_pair))
        train_times.append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        rows = []
        for rec in test_opt:
            sample = to_prediction_sample(rec)
            validate_sample_is_clean(sample, PH_OUTCOME_FIELDS)
            pred = module.predict(model, sample)
            ph = validate_ph_continuous_prediction(
                pred, ph_min, ph_max, where=f"repeat {repeat} fold {fold} {rec.id}")
            rows.append({
                "id": rec.id, "paper_id": rec.paper_id, "repeat": repeat, "fold": fold,
                "polymer": rec.get("polymer"), "label_source": rec.get("label_source"),
                "optimum_type": rec.get("optimum_type"),
                "y_true": float(rec["best_ph"]), "pred": ph,
            })
        predict_times.append(time.perf_counter() - t0)
        per_repeat_rows.setdefault(repeat, []).extend(rows)

        if verbose:
            print(f"  repeat {repeat} fold {fold}: "
                  f"{len(train_opt):>4} train / {len(test_opt):>3} test optimal, "
                  f"{len(train_pair):>6} train pairs", flush=True)

    if not per_repeat_rows:
        raise ValidationError("no predictions were produced")

    # Pool within a repeat, then average across repeats. Each pooled repeat carries
    # every label exactly once (the folds partition all papers).
    per_repeat_metrics = []
    for repeat in sorted(per_repeat_rows):
        rows = per_repeat_rows[repeat]
        y = np.array([r["y_true"] for r in rows], dtype=float)
        p = np.array([r["pred"] for r in rows], dtype=float)
        m = compute_ph_regression_metrics(y, p, config,
                                          paper_ids=[r["paper_id"] for r in rows])
        m.update(compute_ph_activity_metrics(rows, curves))
        m["repeat"] = repeat
        m["openplastic_score"] = ph_activity_score(m, score_scale)
        per_repeat_metrics.append(m)

    scalar_keys = [k for k, v in per_repeat_metrics[0].items()
                   if isinstance(v, (int, float))
                   and k not in ("repeat", "n_samples", "openplastic_score")]
    summary: dict[str, Any] = {}
    for k in scalar_keys:
        mean, sd = M.mean_and_spread(per_repeat_metrics, k)
        summary[k] = round(mean, 6)
        summary[f"{k}_sd"] = round(sd, 6)

    all_rows = [r for rows in per_repeat_rows.values() for r in rows]
    y_all = np.array([r["y_true"] for r in all_rows], dtype=float)
    p_all = np.array([r["pred"] for r in all_rows], dtype=float)
    # The reported score is the score of the averaged metrics (the protocol's
    # aggregation rule); openplastic_score_sd is the spread of the per-repeat scores.
    summary["openplastic_score"] = ph_activity_score(summary, score_scale)
    _, score_sd = M.mean_and_spread(per_repeat_metrics, "openplastic_score")
    summary["openplastic_score_sd"] = round(score_sd, 6)
    summary["n_samples_per_repeat"] = int(per_repeat_metrics[0]["n_samples"])
    summary["train_seconds"] = round(float(np.mean(train_times)), 3)
    summary["predict_seconds"] = round(float(np.mean(predict_times)), 3)
    summary["peak_memory_mb"] = round(peak_memory_mb(), 1)

    otype = [r.get("optimum_type") for r in all_rows]
    interior = [i for i, t in enumerate(otype) if t == "interior"]
    interior_metrics = None
    if interior:                                # approved reporting rule: diagnostic
        m_int = compute_ph_regression_metrics(y_all[interior], p_all[interior], config)
        interior_metrics = {k: round(float(v), 6) for k, v in m_int.items()
                            if isinstance(v, (int, float))}

    return {
        "submission": {
            "directory": model_dir.name,
            "name": meta["name"], "version": meta.get("version"),
            "author": meta.get("author"), "affiliation": meta.get("affiliation"),
            "description": meta.get("description"),
            "github_url": meta.get("github_url"), "publication_url": meta.get("publication_url"),
            "license": meta.get("license"),
            "external_data": meta.get("external_data", []),
            "pretrained_models": meta.get("pretrained_models", []),
        },
        "evaluation": {
            "task": "optimal_ph",
            "results_version": config["results_version"],
            "input_schema": ph_input_schema_identity(),
            "dataset_version": dataset_version,
            "protocol_version": config["protocol_version"],
            "split": split_name,
            "n_repeats": splits["n_repeats"], "n_folds": splits["n_folds"],
            "evaluations_run": n_done,
            "prediction": dict(pred_cfg),
            "score": {"kind": sc["kind"], "scale": score_scale},
            "activity": dict(config["activity"]),
            "evaluated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "evaluator_commit": git_commit(ROOT),
            "dataset_sha256": data.metadata.get("files", {}).get(
                "optimal_ph.jsonl", {}).get("sha256"),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "status": "completed",
        },
        "metrics": summary,
        "per_repeat": per_repeat_metrics,
        "interior_only": {"n": len(interior), "metrics": interior_metrics},
        "breakdown": {
            "by_polymer": M.breakdown_regression(
                y_all, p_all, [r["polymer"] for r in all_rows], min_n=10),
            "by_label_source": M.breakdown_regression(
                y_all, p_all, [r["label_source"] for r in all_rows], min_n=10),
            "by_optimum_type": M.breakdown_regression(
                y_all, p_all, ["none" if t is None else t for t in otype], min_n=10),
            "by_ph_group": M.breakdown_regression(
                y_all, p_all, [M.group_of(v, groups) for v in y_all], min_n=1),
        },
        "predictions": all_rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate a pH submission.")
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset-version", default=None,
                    help="data/dataset/split version to load (default: config)")
    ap.add_argument("--results-version", default=None,
                    help="results directory to write (default: config results_version)")
    ap.add_argument("--split", default=None)
    ap.add_argument("--out", default=None, help="where to write the result JSON")
    ap.add_argument("--limit-folds", type=int, default=None,
                    help="run only the first N evaluations (smoke testing)")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    config = load_ph_config()
    dataset_version = args.dataset_version or config["dataset_version"]
    results_version = args.results_version or config["results_version"]
    split = args.split or config["evaluation"]["split"]
    model_dir = Path(args.model).resolve()

    try:
        result = evaluate_ph_model(model_dir, dataset_version, split, config,
                                   args.limit_folds, verbose=not args.quiet)
    except ValidationError as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 2

    out = Path(args.out) if args.out else (
        ROOT / "results" / "ph" / results_version / "models"
        / f"{model_dir.name}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))

    m = result["metrics"]
    print(f"\n{result['submission']['name']}  (dataset {dataset_version}, "
          f"results {results_version}, {split}, "
          f"{result['evaluation']['evaluations_run']} evaluations)")
    print(f"  OpenPlastic Score   {m['openplastic_score']:.2f} "
          f"± {m.get('openplastic_score_sd', float('nan')):.2f}   "
          f"(paper-macro measured-activity retention)")
    print(f"  retention micro     {m['micro_retention']:.3f}   "
          f"(n={int(m['n_scored'])} scored / {int(m['n_scored']) + int(m['n_unscored'])}"
          f" records, {int(m['n_curves_unusable'])} unusable curves)")
    print(f"  MAE / RMSE          {m['mae']:.3f} / {m['rmse']:.3f} pH   "
          f"R2 {m['r2']:.3f}   Spearman {m['spearman']:.3f}   (diagnostics)")
    print(f"  train / predict     {m['train_seconds']:.1f}s / {m['predict_seconds']:.1f}s")
    try:
        print(f"  -> {out.relative_to(ROOT)}")
    except ValueError:
        print(f"  -> {out}")          # custom --out outside the repo
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
