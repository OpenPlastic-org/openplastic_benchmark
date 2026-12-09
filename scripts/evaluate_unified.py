"""Evaluate canonical temperature models on the unified v0.0.1 benchmark.

The unified master dataset stores the temperature labels, pairwise comparisons and the
shared paper-level split that every task uses. This runner applies the frozen protocol
(``configs/config.yaml``) to any model that implements the standard submission
interface, without rebuilding data or features.

Examples
--------
    .venv/bin/python scripts/evaluate_unified.py --model baseline_plastic_only
    .venv/bin/python scripts/evaluate_unified.py --model active
    .venv/bin/python scripts/evaluate_unified.py --model seqpoly_duo --limit-folds 1 \
        --out runs/_smoke/seqpoly_duo.json

A full run writes ``results/v0.0.13/models/<canonical_id>.json`` (the input used by
``scripts/make_leaderboard.py``) and, unless ``--no-track`` is given, a tracked run under
``runs/temperature/``. A ``--limit-folds`` run is marked partial and writes under
``results/v0.0.13/smoke/`` so it can never enter a published leaderboard. Existing result
files are never overwritten without an explicit ``--overwrite``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmark import metrics as M  # noqa: E402
from benchmark.dataset import (OUTCOME_FIELDS, Record, to_prediction_sample,  # noqa: E402
                               training_view)
from benchmark.evaluate import git_commit  # noqa: E402
from benchmark.scoring import openplastic_score  # noqa: E402
from benchmark.splits import check_no_leakage  # noqa: E402
from benchmark.validation import (ValidationError, load_model_module,  # noqa: E402
                                  validate_metadata, validate_prediction,
                                  validate_sample_is_clean, validate_structure)
from scripts import model_catalog as CATALOG  # noqa: E402
from scripts.run import (MASTER, MASTER_VERSION, PROTOCOLS, SPLIT_FILE,  # noqa: E402
                         iter_folds, load_config, load_rows, load_splits, log,
                         partition, peak_memory_mb, read_jsonl, summarize)
from src import tracking  # noqa: E402

DATASET_VERSION = MASTER_VERSION
RESULTS_VERSION = "v0.0.13"
PROTOCOL_VERSION = PROTOCOLS["temperature"]
TASK = "temperature"
SPLIT_NAME = "cross_paper"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dataset_fingerprint() -> str:
    """Hash the two master temperature views and the shared split file."""
    digest = hashlib.sha256()
    for path in (MASTER / "views/temperature/optimal_temperature.jsonl",
                 MASTER / "views/temperature/temperature_pairs.jsonl",
                 SPLIT_FILE):
        digest.update(path.name.encode())
        digest.update(_sha256_file(path).encode())
    return digest.hexdigest()


def fold_signature(rows: list[dict[str, Any]], splits: dict[str, Any]) -> str:
    """Stable hash of every held-out record id, per repeat/fold.

    Two models evaluated with the same split must produce the same signature. It is
    recorded in each result so a reader can verify that the test samples are identical.
    """
    digest = hashlib.sha256()
    for repeat, fold, test_papers in iter_folds(splits):
        test_ids = sorted(row["id"] for row in rows
                          if row["paper_id"] in test_papers)
        digest.update(f"{repeat}:{fold}\n".encode())
        digest.update("\n".join(test_ids).encode())
        digest.update(b"\n")
    return digest.hexdigest()


def resolve_model_dir(spec: str) -> Path:
    path = Path(spec)
    if path.is_dir():
        return path.resolve()
    canonical = CATALOG.resolve(spec)
    for candidate in (ROOT / "src" / "models" / canonical,
                      ROOT / "submissions" / canonical):
        if candidate.is_dir():
            return candidate.resolve()
    raise SystemExit(
        f"unknown model {spec!r}: pass a directory or a canonical id from "
        f"{Path('model_catalog.json').as_posix()}")


def load_pair_rows() -> list[dict[str, Any]]:
    """Read the pairwise comparison view once per process (it is ~20 MB)."""
    global _PAIR_ROWS
    if _PAIR_ROWS is None:
        _PAIR_ROWS = read_jsonl(
            MASTER / "views/temperature/temperature_pairs.jsonl")
    return _PAIR_ROWS


_PAIR_ROWS: list[dict[str, Any]] | None = None


def evaluate_temperature_model(model_dir: Path, limit_folds: int | None = None,
                               verbose: bool = True) -> dict[str, Any]:
    validate_structure(model_dir)
    meta = validate_metadata(model_dir)
    module = load_model_module(model_dir)

    config = load_config(TASK)
    task_cfg, ev = config["task"], config["evaluation"]
    grid = [float(g) for g in task_cfg["temperature_grid"]]
    groups = config["macro_groups"]
    has_score_fn = callable(getattr(module, "score_temperature", None))

    rows = load_rows("temperature")
    splits = load_splits()
    labelled = [row for row in rows
                if row.get("paper_id") and row.get("best_temperature") is not None]
    if not labelled:
        raise ValidationError("no labelled temperature records in the master dataset")

    per_repeat_rows: dict[int, list[dict[str, Any]]] = {}
    pair_correct: dict[int, list[bool]] = {}
    predictions: list[dict[str, Any]] = []
    fold_metrics: list[dict[str, Any]] = []
    train_times: list[float] = []
    predict_times: list[float] = []
    n_done = 0
    expected = int(splits["n_repeats"]) * int(splits["n_folds"])

    for repeat, fold, test_papers in iter_folds(splits):
        if limit_folds is not None and n_done >= limit_folds:
            break
        n_done += 1

        train, test = partition(labelled, test_papers)
        if not test:
            continue
        train_pairs, test_pairs = partition(load_pair_rows(), test_papers)
        check_no_leakage(
            [Record(row) for row in train],
            [Record(row) for row in train_pairs],
            [Record(row) for row in test],
        )

        train_opt_view = training_view([Record(row) for row in train])
        train_pair_view = training_view([Record(row) for row in train_pairs])

        started = time.perf_counter()
        model = module.train(train_opt_view, train_pair_view)
        train_times.append(time.perf_counter() - started)

        started = time.perf_counter()
        fold_rows: list[dict[str, Any]] = []
        for row in test:
            sample = to_prediction_sample(Record(row))
            validate_sample_is_clean(sample, OUTCOME_FIELDS)
            pred = module.predict(model, sample)
            temps = validate_prediction(
                pred, grid, task_cfg["n_recommendations"],
                task_cfg["temperature_min"], task_cfg["temperature_max"],
                task_cfg["require_distinct"],
                where=f"repeat {repeat} fold {fold} {row['id']}",
            )
            fold_rows.append({
                "id": row["id"], "paper_id": row["paper_id"],
                "repeat": repeat, "fold": fold,
                "polymer": row.get("polymer"),
                "label_source": row.get("label_source"),
                "y_true": float(row["best_temperature"]), "pred": temps,
            })
        predict_times.append(time.perf_counter() - started)

        if has_score_fn and test_pairs:
            correct: list[bool] = []
            for row in test_pairs:
                sample = to_prediction_sample(Record(row))
                validate_sample_is_clean(sample, OUTCOME_FIELDS)
                try:
                    s1 = float(module.score_temperature(
                        model, sample, float(row["temperature_1"])))
                    s2 = float(module.score_temperature(
                        model, sample, float(row["temperature_2"])))
                except Exception as exc:                      # optional interface
                    raise ValidationError(
                        f"score_temperature failed: {exc}") from exc
                if s1 == s2:
                    continue
                correct.append((1 if s1 > s2 else 2) == int(row["preferred"]))
            pair_correct.setdefault(repeat, []).extend(correct)

        per_repeat_rows.setdefault(repeat, []).extend(fold_rows)
        predictions.extend(fold_rows)

        fold_y = np.array([r["y_true"] for r in fold_rows], dtype=float)
        fold_p = np.array([r["pred"] for r in fold_rows], dtype=float)
        fold_metric = M.compute_all(
            fold_y, fold_p, ev["tolerance_c"], ev["secondary_tolerance_c"], groups)
        fold_metrics.append({
            "repeat": repeat, "fold": fold,
            "n_train": len(train), "n_test": len(test),
            "train_seconds": round(train_times[-1], 4),
            "predict_seconds": round(predict_times[-1], 4),
            "openplastic_score": openplastic_score(
                fold_metric, config["score"]["weights"], config["score"]["scale"]),
            "micro_top1": fold_metric["micro_top1"],
            "micro_top3": fold_metric["micro_top3"],
            "macro_top1": fold_metric["macro_top1"],
            "top1_mae": fold_metric["top1_mae"],
        })
        if verbose:
            print(f"  repeat {repeat} fold {fold}: {len(train):>4} train / "
                  f"{len(test):>3} test optimal, {len(train_pairs):>5} train pairs",
                  flush=True)

    if not predictions:
        raise ValidationError("no predictions were produced")

    repeat_metrics = []
    for repeat in sorted(per_repeat_rows):
        out = per_repeat_rows[repeat]
        y = np.array([r["y_true"] for r in out], dtype=float)
        p = np.array([r["pred"] for r in out], dtype=float)
        metric = M.compute_all(
            y, p, ev["tolerance_c"], ev["secondary_tolerance_c"], groups)
        metric["repeat"] = repeat
        if pair_correct.get(repeat):
            metric["pairwise_accuracy"] = M.pairwise_accuracy(pair_correct[repeat])
        repeat_metrics.append(metric)

    summary = summarize(repeat_metrics, skip=("repeat", "n_samples"))
    summary["openplastic_score"] = openplastic_score(
        summary, config["score"]["weights"], config["score"]["scale"])
    summary["n_samples_per_repeat"] = int(repeat_metrics[0]["n_samples"])
    summary["train_seconds"] = round(float(np.mean(train_times)), 3)
    summary["predict_seconds"] = round(float(np.mean(predict_times)), 3)
    summary["peak_memory_mb"] = peak_memory_mb()

    all_rows = [r for rows in per_repeat_rows.values() for r in rows]
    y_all = np.array([r["y_true"] for r in all_rows], dtype=float)
    p_all = np.array([r["pred"] for r in all_rows], dtype=float)
    breakdown = {
        "by_polymer": M.breakdown(
            y_all, p_all, [r["polymer"] for r in all_rows],
            ev["tolerance_c"], min_n=10),
        "by_label_source": M.breakdown(
            y_all, p_all, [r["label_source"] for r in all_rows],
            ev["tolerance_c"], min_n=10),
        "by_temperature_group": M.breakdown(
            y_all, p_all, [M.group_of(v, groups) for v in y_all],
            ev["tolerance_c"], min_n=10),
    }

    canonical = CATALOG.resolve(model_dir.name)
    catalog_entry = CATALOG.entry(canonical, task=TASK) or {}
    status = "completed" if n_done >= expected else "partial"

    result = {
        "submission": {
            "directory": canonical,
            "name": meta.get("display_name")
                    or catalog_entry.get("display_name") or meta["name"],
            "version": meta.get("version"),
            "author": meta.get("author"),
            "affiliation": meta.get("affiliation"),
            "description": meta.get("description"),
            "architecture": meta.get("architecture") or catalog_entry.get("architecture"),
            "inputs": meta.get("inputs") or catalog_entry.get("inputs"),
            "prediction": meta.get("prediction") or catalog_entry.get("prediction"),
            "github_url": meta.get("github_url"),
            "publication_url": meta.get("publication_url"),
            "license": meta.get("license"),
            "external_data": meta.get("external_data", []),
            "pretrained_models": meta.get("pretrained_models", []),
            "implements_score_temperature": callable(
                getattr(module, "score_temperature", None)),
        },
        "evaluation": {
            "dataset_version": DATASET_VERSION,
            "protocol_version": PROTOCOL_VERSION,
            "split": SPLIT_NAME,
            "n_repeats": splits["n_repeats"],
            "n_folds": splits["n_folds"],
            "evaluations_run": n_done,
            "expected_evaluations": expected,
            "tolerance_c": ev["tolerance_c"],
            "evaluated_utc": datetime.now(timezone.utc).strftime(
                "%Y-%m-%dT%H:%M:%SZ"),
            "evaluator_commit": git_commit(ROOT),
            "dataset_sha256": dataset_fingerprint(),
            "test_ids_sha256": fold_signature(rows, splits),
            "status": status,
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "metrics": summary,
        "per_repeat": repeat_metrics,
        "breakdown": breakdown,
        "predictions": predictions,
        "fold_metrics": fold_metrics,
    }
    return result


def _run_config(model_id: str, model_dir: Path, splits: dict[str, Any],
                config: dict[str, Any]) -> dict[str, Any]:
    return {
        "model": model_id,
        "task": TASK,
        "dataset": {
            "namespace": "master",
            "version": DATASET_VERSION,
            "path": MASTER.relative_to(ROOT).as_posix(),
            "views": [
                "views/temperature/optimal_temperature.jsonl",
                "views/temperature/temperature_pairs.jsonl",
            ],
        },
        "split": {
            "name": splits["split_name"],
            "path": SPLIT_FILE.relative_to(ROOT).as_posix(),
            "group_by": splits["group_by"],
            "n_repeats": splits["n_repeats"],
            "n_folds": splits["n_folds"],
            "base_seed": splits["base_seed"],
        },
        "protocol_version": PROTOCOL_VERSION,
        "results_version": RESULTS_VERSION,
        "model_source": model_dir.relative_to(ROOT).as_posix(),
        "parameters": {
            "temperature_grid": config["task"].get("temperature_grid"),
            "temperature_tolerance": config["evaluation"].get("tolerance_c"),
            "n_recommendations": config["task"].get("n_recommendations"),
            "inputs": "pre-experiment schema features + polymer/enzyme identity",
        },
    }


def run_one(spec: str, limit_folds: int | None, out: Path | None,
            track: bool, verbose: bool, overwrite: bool = False) -> dict[str, Any]:
    model_dir = resolve_model_dir(spec)
    model_id = CATALOG.resolve(model_dir.name)
    if out is None:
        candidate = (ROOT / "results" / RESULTS_VERSION
                     / ("smoke" if limit_folds else "models") / f"{model_id}.json")
    else:
        candidate = out
    if candidate.exists() and not overwrite:
        raise SystemExit(
            f"refusing to overwrite existing result {candidate}; "
            "pass --overwrite to replace it")
    result = evaluate_temperature_model(
        model_dir, limit_folds=limit_folds, verbose=verbose)
    partial = result["evaluation"]["status"] != "completed"

    if out is None:
        out = (ROOT / "results" / RESULTS_VERSION / "smoke" / f"{model_id}.json"
               if partial else
               ROOT / "results" / RESULTS_VERSION / "models" / f"{model_id}.json")
    if out.exists() and not overwrite:
        raise SystemExit(
            f"refusing to overwrite existing result {out}; pass --overwrite to replace it")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))

    entry = None
    if track and not partial:
        config = load_config(TASK)
        splits = load_splits()
        run_path = tracking.create_run(
            TASK, model_id, _run_config(model_id, model_dir, splits, config),
            model_source=model_dir,
            command=" ".join([sys.executable, *sys.argv]))
        log(run_path, f"task={TASK} dataset={DATASET_VERSION} "
                      f"split={splits['split_name']} "
                      f"{splits['n_repeats']}x{splits['n_folds']} "
                      f"model={model_id}")
        log(run_path, f"metrics: openplastic_score="
                      f"{result['metrics'].get('openplastic_score')}")
        entry = tracking.finalize_run(
            run_path,
            result=result,
            metrics=result["metrics"],
            predictions=result["predictions"],
            fold_metrics=result["fold_metrics"],
            model_source=model_dir,
            dataset_version=DATASET_VERSION,
            protocol_version=PROTOCOL_VERSION,
            results_version=RESULTS_VERSION,
        )

    metrics = result["metrics"]
    print(f"\n{result['submission']['name']}  ({DATASET_VERSION}, {SPLIT_NAME}, "
          f"{result['evaluation']['evaluations_run']}/{result['evaluation']['expected_evaluations']} evaluations)")
    print(f"  OpenPlastic Score   {metrics['openplastic_score']:.2f}")
    print(f"  micro top-1/2/3     {metrics['micro_top1']:.3f} / "
          f"{metrics['micro_top2']:.3f} / {metrics['micro_top3']:.3f}")
    print(f"  macro top-1/2/3     {metrics['macro_top1']:.3f} / "
          f"{metrics['macro_top2']:.3f} / {metrics['macro_top3']:.3f}")
    print(f"  top-1 MAE / RMSE    {metrics['top1_mae']:.2f} / "
          f"{metrics['top1_rmse']:.2f} C")
    print(f"  train / predict     {metrics['train_seconds']:.1f}s / "
          f"{metrics['predict_seconds']:.1f}s")
    print(f"  test-id signature   {result['evaluation']['test_ids_sha256'][:16]}...")
    print(f"  -> {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}")
    if entry:
        print(f"  tracked run         {entry['path']}")
    elif partial:
        print("  partial run: not tracked and not publishable")
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True,
                    help="canonical id, alias, model directory, or 'active'")
    ap.add_argument("--limit-folds", type=int, default=None,
                    help="run only the first N evaluations (smoke test; never published)")
    ap.add_argument("--out", type=Path, default=None,
                    help="result JSON path (default: results/v0.0.13/models/<id>.json)")
    ap.add_argument("--no-track", action="store_true",
                    help="write the result JSON but do not create a tracked run")
    ap.add_argument("--overwrite", action="store_true",
                    help="replace an existing result file (refused by default)")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    specs = (CATALOG.active_ids(TASK, RESULTS_VERSION)
             if args.model == "active" else [args.model])
    if len(specs) > 1 and args.out is not None:
        ap.error("--out names one result file; use --model for a single model")
    for spec in specs:
        run_one(spec, args.limit_folds, args.out, not args.no_track,
                verbose=not args.quiet, overwrite=args.overwrite)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
