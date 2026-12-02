"""Run a pH submission through the optimal-pH protocol.

    python -m benchmark.ph_evaluate --model submissions/ph_baseline_prior

Same protocol shape as the temperature evaluator (benchmark/evaluate.py): for each of
n_repeats x n_folds evaluations, hold out a set of papers, train on everything else
from BOTH pH datasets, predict for the held-out optimal-pH records, keep the
predictions. Out-of-fold predictions are pooled within a repeat, metrics are computed
on the pooled predictions, and per-repeat metrics are averaged across repeats.

This is a separate runner (not a --task flag) so the frozen temperature evaluator is
never touched; both share benchmark/metrics, benchmark/splits and the scoring blend.
The model only ever receives training records and label-free prediction samples.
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
from benchmark.dataset import training_view
from benchmark.ph_task import (PH_OUTCOME_FIELDS, compute_ph_context_metrics,
                               compute_ph_metrics, load_ph_config, load_ph_curves,
                               load_ph_dataset, load_ph_splits, ph_openplastic_score,
                               to_prediction_sample, validate_ph_prediction)
from benchmark.splits import check_no_leakage, iter_folds, partition
from benchmark.validation import (ValidationError, load_model_module,
                                  validate_metadata, validate_sample_is_clean,
                                  validate_structure)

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


def evaluate_ph_model(model_dir: Path, dataset_version: str, split_name: str,
                      config: dict[str, Any], limit_folds: int | None = None,
                      verbose: bool = True) -> dict[str, Any]:
    validate_structure(model_dir)
    meta = validate_metadata(model_dir)
    module = load_model_module(model_dir)

    data = load_ph_dataset(dataset_version, ROOT)
    splits = load_ph_splits(dataset_version, split_name, ROOT)
    task, ev = config["task"], config["evaluation"]
    grid = task["ph_grid"]
    groups = config["macro_groups"]
    # Dataset context for the ph_v0.3 metrics: which experiment each optimum record
    # belongs to (for the experiment-balanced pairwise accuracy) and the measured
    # activity curves (for retention). Both are read-only provenance artifacts.
    exp_of = {rec.id: rec.get("experiment_id") for rec in data.optimal}
    curves = load_ph_curves(ROOT)

    has_score_fn = callable(getattr(module, "score_ph", None))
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
            validate_sample_is_clean(sample, PH_OUTCOME_FIELDS)
            pred = module.predict(model, sample)
            phs = validate_ph_prediction(pred, grid, task["n_recommendations"],
                                         task["ph_min"], task["ph_max"],
                                         task["require_distinct"],
                                         where=f"repeat {repeat} fold {fold} {rec.id}")
            rows.append({
                "id": rec.id, "paper_id": rec.paper_id, "repeat": repeat, "fold": fold,
                "polymer": rec.get("polymer"), "label_source": rec.get("label_source"),
                "optimum_type": rec.get("optimum_type"),
                "y_true": float(rec["best_ph"]), "pred": phs,
            })
        predict_times.append(time.perf_counter() - t0)
        per_repeat_rows.setdefault(repeat, []).extend(rows)

        if has_score_fn and test_pair:
            correct = []
            for rec in test_pair:
                s = to_prediction_sample(rec)
                try:
                    s1 = float(module.score_ph(model, s, float(rec["ph_1"])))
                    s2 = float(module.score_ph(model, s, float(rec["ph_2"])))
                except Exception as exc:                      # optional interface
                    raise ValidationError(f"score_ph failed: {exc}") from exc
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
        m = compute_ph_metrics(y, p, config, paper_ids=[r["paper_id"] for r in rows])
        m.update(compute_ph_context_metrics(rows, data.pairs, exp_of, curves))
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
    summary["openplastic_score"] = ph_openplastic_score(
        summary, config["score"]["weights"], config["score"]["scale"])
    summary["n_samples_per_repeat"] = int(per_repeat_metrics[0]["n_samples"])
    summary["train_seconds"] = round(float(np.mean(train_times)), 3)
    summary["predict_seconds"] = round(float(np.mean(predict_times)), 3)
    summary["peak_memory_mb"] = round(peak_memory_mb(), 1)

    tol = ev["tolerance_ph"]
    otype = [r.get("optimum_type") for r in all_rows]
    interior = [i for i, t in enumerate(otype) if t == "interior"]
    interior_metrics = None
    if interior:                                # approved reporting rule: diagnostic
        m_int = compute_ph_metrics(y_all[interior], p_all[interior], config)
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
            "implements_score_ph": has_score_fn,
        },
        "evaluation": {
            "task": "optimal_ph",
            "dataset_version": dataset_version,
            "protocol_version": config["protocol_version"],
            "split": split_name,
            "n_repeats": splits["n_repeats"], "n_folds": splits["n_folds"],
            "evaluations_run": n_done,
            "tolerance_ph": tol,
            "soft_sigma_ph": config["score"].get("soft_sigma_ph"),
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
            "by_polymer": M.breakdown(y_all, p_all, [r["polymer"] for r in all_rows],
                                      tol, min_n=10),
            "by_label_source": M.breakdown(y_all, p_all,
                                           [r["label_source"] for r in all_rows],
                                           tol, min_n=10),
            "by_optimum_type": M.breakdown(y_all, p_all,
                                           ["none" if t is None else t for t in otype],
                                           tol, min_n=10),
            "by_ph_group": M.breakdown(
                y_all, p_all,
                [M.group_of(v, groups) for v in y_all], tol, min_n=10),
        },
        "predictions": all_rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate a pH submission.")
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset-version", default=None,
                    help="dataset/split version to load (default: config)")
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
    pw = m.get("pairwise_accuracy_exp_balanced")
    cov = m.get("pairwise_resolved_share")
    if isinstance(pw, (int, float)):
        pw_s = (f"{pw:.3f}  ({cov:.0%} of comparisons resolvable)"
                if isinstance(cov, (int, float)) else f"{pw:.3f}")
    else:
        pw_s = "none resolved"
    print(f"\n{result['submission']['name']}  (dataset {dataset_version}, "
          f"results {results_version}, {split}, "
          f"{result['evaluation']['evaluations_run']} evaluations)")
    print(f"  OpenPlastic Score   {m['openplastic_score']:.2f}")
    print(f"  micro soft          {m['micro_soft']:.3f}   "
          f"paper-macro soft    {m['paper_macro_soft']:.3f}")
    print(f"  soft top-3          {m['soft_top3']:.3f}   "
          f"pairwise exp-bal.   {pw_s}")
    if m.get("activity_retention") is not None:
        print(f"  activity retention  {m['activity_retention']:.3f}   "
              f"(n={int(m['retention_n_curves'])} measured curves)")
    print(f"  top-1 MAE / RMSE    {m['top1_mae']:.3f} / {m['top1_rmse']:.3f} pH "
          f" (legacy: tol top-1 {m['micro_top1']:.3f})")
    if "pairwise_accuracy" in m:
        print(f"  pairwise accuracy   {m['pairwise_accuracy']:.3f}  (score_ph diagnostic)")
    print(f"  train / predict     {m['train_seconds']:.1f}s / {m['predict_seconds']:.1f}s")
    try:
        print(f"  -> {out.relative_to(ROOT)}")
    except ValueError:
        print(f"  -> {out}")          # custom --out outside the repo
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
