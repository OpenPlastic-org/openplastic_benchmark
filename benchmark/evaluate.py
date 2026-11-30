"""Run a submission through the official protocol.

    python -m benchmark.evaluate --model submissions/baseline_plastic_only \\
        --dataset-version v1.0 --split cross_paper

For each of the n_repeats x n_folds evaluations: hold out a set of papers, train on
everything else from BOTH datasets, predict for the held-out optimal-temperature
records, and keep the predictions. Metrics are computed on the pooled out-of-fold
predictions of each repeat, then averaged across repeats.

The model only ever receives training records and label-free prediction samples. It is
never handed the test set, the fold structure, or the dataset as a whole.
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
from benchmark.dataset import (OUTCOME_FIELDS, load_dataset, to_prediction_sample,
                               training_view)
from benchmark.scoring import load_config, openplastic_score
from benchmark.splits import check_no_leakage, iter_folds, load_splits, partition
from benchmark.validation import (ValidationError, load_model_module,
                                  validate_metadata, validate_prediction,
                                  validate_sample_is_clean, validate_structure)

ROOT = Path(__file__).resolve().parents[1]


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


def evaluate_model(model_dir: Path, dataset_version: str, split_name: str,
                   config: dict[str, Any], limit_folds: int | None = None,
                   verbose: bool = True) -> dict[str, Any]:
    validate_structure(model_dir)
    meta = validate_metadata(model_dir)
    module = load_model_module(model_dir)

    data = load_dataset(dataset_version, ROOT)
    splits = load_splits(dataset_version, split_name, ROOT)
    task, ev = config["task"], config["evaluation"]
    grid = task["temperature_grid"]
    groups = config["macro_groups"]

    has_score_fn = callable(getattr(module, "score_temperature", None))
    per_repeat_rows: dict[int, list[dict[str, Any]]] = {}
    pair_correct: dict[int, list[bool]] = {}
    train_times: list[float] = []
    predict_times: list[float] = []
    n_done = 0

    for repeat, fold, test_papers in iter_folds(splits):
        if limit_folds is not None and n_done >= limit_folds:
            break
        n_done += 1

        train_opt, test_opt = partition(data.optimal, test_papers)
        train_pair, test_pair = partition(data.pairs, test_papers)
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
            validate_sample_is_clean(sample, OUTCOME_FIELDS)
            pred = module.predict(model, sample)
            temps = validate_prediction(pred, grid, task["n_recommendations"],
                                        task["temperature_min"], task["temperature_max"],
                                        task["require_distinct"],
                                        where=f"repeat {repeat} fold {fold} {rec.id}")
            rows.append({
                "id": rec.id, "paper_id": rec.paper_id, "repeat": repeat, "fold": fold,
                "polymer": rec.get("polymer"), "label_source": rec.get("label_source"),
                "y_true": float(rec["best_temperature"]), "pred": temps,
            })
        predict_times.append(time.perf_counter() - t0)
        per_repeat_rows.setdefault(repeat, []).extend(rows)

        if has_score_fn and test_pair:
            correct = []
            for rec in test_pair:
                s = to_prediction_sample(rec)
                try:
                    s1 = float(module.score_temperature(model, s, float(rec["temperature_1"])))
                    s2 = float(module.score_temperature(model, s, float(rec["temperature_2"])))
                except Exception as exc:                      # optional interface
                    raise ValidationError(f"score_temperature failed: {exc}") from exc
                if s1 == s2:
                    continue
                correct.append((1 if s1 > s2 else 2) == int(rec["preferred"]))
            pair_correct.setdefault(repeat, []).extend(correct)

        if verbose:
            print(f"  repeat {repeat} fold {fold}: "
                  f"{len(train_opt):>4} train / {len(test_opt):>3} test optimal, "
                  f"{len(train_pair):>6} train pairs", flush=True)

    if not per_repeat_rows:
        raise ValidationError("no predictions were produced")

    # Pool within a repeat, then average across repeats.
    per_repeat_metrics = []
    for repeat in sorted(per_repeat_rows):
        rows = per_repeat_rows[repeat]
        y = np.array([r["y_true"] for r in rows], dtype=float)
        p = np.array([r["pred"] for r in rows], dtype=float)
        m = M.compute_all(y, p, ev["tolerance_c"], ev["secondary_tolerance_c"], groups)
        m["repeat"] = repeat
        if repeat in pair_correct:
            m["pairwise_accuracy"] = M.pairwise_accuracy(pair_correct[repeat])
        per_repeat_metrics.append(m)

    scalar_keys = [k for k, v in per_repeat_metrics[0].items()
                   if isinstance(v, (int, float)) and k not in ("repeat", "n_samples")]
    summary: dict[str, Any] = {}
    for k in scalar_keys:
        mean, sd = M.mean_and_spread(per_repeat_metrics, k)
        summary[k] = round(mean, 6)
        summary[f"{k}_sd"] = round(sd, 6)

    all_rows = [r for rows in per_repeat_rows.values() for r in rows]
    y_all = np.array([r["y_true"] for r in all_rows], dtype=float)
    p_all = np.array([r["pred"] for r in all_rows], dtype=float)
    summary["openplastic_score"] = openplastic_score(
        summary, config["score"]["weights"], config["score"]["scale"])
    summary["n_samples_per_repeat"] = int(per_repeat_metrics[0]["n_samples"])
    summary["train_seconds"] = round(float(np.mean(train_times)), 3)
    summary["predict_seconds"] = round(float(np.mean(predict_times)), 3)
    summary["peak_memory_mb"] = round(peak_memory_mb(), 1)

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
            "implements_score_temperature": has_score_fn,
        },
        "evaluation": {
            "dataset_version": dataset_version,
            "protocol_version": config["protocol_version"],
            "split": split_name,
            "n_repeats": splits["n_repeats"], "n_folds": splits["n_folds"],
            "evaluations_run": n_done,
            "tolerance_c": ev["tolerance_c"],
            "evaluated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "evaluator_commit": git_commit(ROOT),
            "dataset_sha256": data.metadata.get("files", {}).get(
                "optimal_temperature.jsonl", {}).get("sha256"),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "status": "completed",
        },
        "metrics": summary,
        "per_repeat": per_repeat_metrics,
        "breakdown": {
            "by_polymer": M.breakdown(y_all, p_all, [r["polymer"] for r in all_rows],
                                      ev["tolerance_c"], min_n=10),
            "by_label_source": M.breakdown(y_all, p_all,
                                           [r["label_source"] for r in all_rows],
                                           ev["tolerance_c"], min_n=10),
            "by_temperature_group": M.breakdown(
                y_all, p_all,
                [M.group_of(v, groups) for v in y_all], ev["tolerance_c"], min_n=10),
        },
        "predictions": all_rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate a submission.")
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset-version", default=None)
    ap.add_argument("--split", default=None)
    ap.add_argument("--out", default=None, help="where to write the result JSON")
    ap.add_argument("--limit-folds", type=int, default=None,
                    help="run only the first N evaluations (smoke testing)")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    config = load_config()
    version = args.dataset_version or config["dataset_version"]
    split = args.split or config["evaluation"]["split"]
    model_dir = Path(args.model).resolve()

    try:
        result = evaluate_model(model_dir, version, split, config,
                                args.limit_folds, verbose=not args.quiet)
    except ValidationError as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 2

    out = Path(args.out) if args.out else (
        ROOT / "results" / version / "models" / f"{model_dir.name}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))

    m = result["metrics"]
    print(f"\n{result['submission']['name']}  ({version}, {split}, "
          f"{result['evaluation']['evaluations_run']} evaluations)")
    print(f"  OpenPlastic Score   {m['openplastic_score']:.2f}")
    print(f"  micro top-1/2/3     {m['micro_top1']:.3f} / {m['micro_top2']:.3f} / "
          f"{m['micro_top3']:.3f}")
    print(f"  macro top-1/2/3     {m['macro_top1']:.3f} / {m['macro_top2']:.3f} / "
          f"{m['macro_top3']:.3f}")
    print(f"  top-1 MAE / RMSE    {m['top1_mae']:.2f} / {m['top1_rmse']:.2f} C")
    if "pairwise_accuracy" in m:
        print(f"  pairwise accuracy   {m['pairwise_accuracy']:.3f}  (diagnostic only)")
    print(f"  train / predict     {m['train_seconds']:.1f}s / {m['predict_seconds']:.1f}s")
    print(f"  -> {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
