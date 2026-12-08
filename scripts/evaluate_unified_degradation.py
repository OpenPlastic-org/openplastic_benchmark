"""Evaluate canonical biodegradation models on the unified Data 2.0 benchmark.

The unified master dataset carries every degradation label and the shared paper-level
split that temperature and pH also use. This runner applies the frozen
``biodegradation_v0.1`` protocol independently to mass loss, depolymerization and
conversion: one model per endpoint and one score per endpoint. The leaderboard builder
may add a declared 45/45/10 summary; this runner never averages endpoints itself.

Examples
--------
    .venv/bin/python scripts/evaluate_unified_degradation.py \
        --model biodegradation_baseline_polymer_only
    .venv/bin/python scripts/evaluate_unified_degradation.py --model active
    .venv/bin/python scripts/evaluate_unified_degradation.py --model biodegradation_seqpoly \
        --limit-folds 1 --out runs/_smoke/biodegradation_seqpoly.json

A full run writes ``results/biodegradation/v0.0.11/models/<canonical_id>.json`` (the
input used by ``scripts/make_biodegradation_leaderboard.py``) and, unless
``--no-track`` is given, a tracked run under ``runs/degradation/``. A ``--limit-folds``
run is marked partial and writes under ``results/biodegradation/v0.0.11/smoke/`` so it
can never enter a published leaderboard. Existing result files are never overwritten
without an explicit ``--overwrite``.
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

from benchmark.biodegradation import (  # noqa: E402
    metrics as degradation_metrics,
    prediction_view,
    training_view,
    validate_prediction,
)
from benchmark.evaluate import git_commit  # noqa: E402
from benchmark.validation import (  # noqa: E402
    ValidationError,
    load_model_module,
    validate_metadata,
    validate_structure,
)
from scripts import model_catalog as CATALOG  # noqa: E402
from scripts.run import (  # noqa: E402
    MASTER,
    MASTER_VERSION,
    SPLIT_FILE,
    iter_folds,
    json_safe,
    load_config,
    load_splits,
    log,
    partition,
    peak_memory_mb,
    read_jsonl,
)
from src import tracking  # noqa: E402

TASK = "degradation"
RESULTS_VERSION = "v0.0.11"
DATASET_VERSION = MASTER_VERSION
SPLIT_NAME = "cross_paper"
VIEW_PATH = MASTER / "views/degradation/measurements.jsonl"
SCHEMA_PATH = MASTER / "views/degradation/feature_schema.json"
PROTOCOL_VERSION = load_config(TASK)["protocol_version"]

OUTCOME_FIELDS = frozenset({"degradation_percent", "endpoint"})


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dataset_fingerprint() -> str:
    """Hash the master degradation view and the shared split file."""
    digest = hashlib.sha256()
    for path in (VIEW_PATH, SPLIT_FILE):
        digest.update(path.name.encode())
        digest.update(_sha256_file(path).encode())
    return digest.hexdigest()


def fold_signature(rows: list[dict[str, Any]], splits: dict[str, Any]) -> str:
    """Stable hash of every held-out record id, per endpoint, repeat and fold."""
    digest = hashlib.sha256()
    for repeat, fold, test_papers in iter_folds(splits):
        for endpoint in sorted({row["endpoint"] for row in rows}):
            test_ids = sorted(row["id"] for row in rows
                              if row["endpoint"] == endpoint
                              and row["paper_id"] in test_papers)
            digest.update(f"{endpoint}:{repeat}:{fold}\n".encode())
            digest.update("\n".join(test_ids).encode())
            digest.update(b"\n")
    return digest.hexdigest()


def coverage_audit(rows: list[dict[str, Any]], schema: dict[str, Any]) -> dict[str, Any]:
    """Report endpoint coverage and prove the endpoint never reaches model inputs."""
    allowed = set(schema["input_fields"])
    forbidden = sorted({
        key for row in rows for key in prediction_view(row) if key in OUTCOME_FIELDS
    })
    return {
        "n_records": len(rows),
        "n_papers": len({row["paper_id"] for row in rows}),
        "endpoints": {
            endpoint: {
                "records": sum(row["endpoint"] == endpoint for row in rows),
                "papers": len({row["paper_id"] for row in rows
                               if row["endpoint"] == endpoint}),
            }
            for endpoint in sorted({row["endpoint"] for row in rows})
        },
        "input_fields": sorted(allowed),
        "excluded_inputs": list(schema.get("excluded_inputs") or []),
        "endpoint_absent_from_inputs": not forbidden,
        "outcome_fields": sorted(OUTCOME_FIELDS),
    }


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


def _summary(per_repeat: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for key in ("mae", "rmse", "r2", "score", "paper_macro_mae"):
        values = [m[key] for m in per_repeat if m.get(key) is not None]
        summary[key] = round(float(np.mean(values)), 6) if values else None
        summary[f"{key}_sd"] = (round(float(np.std(values, ddof=1)), 6)
                                if len(values) > 1 else None)
    return summary


def evaluate_degradation_model(model_dir: Path, limit_folds: int | None = None,
                               verbose: bool = True) -> dict[str, Any]:
    validate_structure(model_dir)
    meta = validate_metadata(model_dir)
    module = load_model_module(model_dir)

    config = load_config(TASK)
    task_cfg, ev = config["task"], config["evaluation"]
    endpoints = list(task_cfg["endpoints"])
    prediction_min = float(task_cfg["prediction_min"])
    prediction_max = float(task_cfg["prediction_max"])

    schema = json.loads(SCHEMA_PATH.read_text())
    rows = list(read_jsonl(VIEW_PATH))
    splits = load_splits()
    audit = coverage_audit(rows, schema)
    if not audit["endpoint_absent_from_inputs"]:
        raise ValidationError("degradation model inputs carry the endpoint or target")

    missing = [endpoint for endpoint in endpoints
               if not any(row["endpoint"] == endpoint for row in rows)]
    if missing:
        raise ValidationError(f"missing degradation endpoints: {missing}")

    endpoint_results: dict[str, Any] = {}
    all_predictions: list[dict[str, Any]] = []
    all_fold_metrics: list[dict[str, Any]] = []
    all_train_times: list[float] = []
    all_predict_times: list[float] = []
    n_done = 0
    endpoint_expected: dict[str, int] = {}
    empty_folds: dict[str, list[dict[str, int]]] = {}
    for endpoint in endpoints:
        records = [row for row in rows if row["endpoint"] == endpoint]
        endpoint_expected[endpoint] = sum(
            1 for _, _, test_papers in iter_folds(splits)
            if any(row["paper_id"] in test_papers for row in records))
        empty_folds[endpoint] = [
            {"repeat": repeat, "fold": fold}
            for repeat, fold, test_papers in iter_folds(splits)
            if not any(row["paper_id"] in test_papers for row in records)
        ]
    expected = sum(endpoint_expected.values())

    for endpoint in endpoints:
        records = [row for row in rows if row["endpoint"] == endpoint]
        per_repeat: dict[int, list[dict[str, Any]]] = {}
        predictions: list[dict[str, Any]] = []
        fold_selection: list[dict[str, Any]] = []
        train_times: list[float] = []
        predict_times: list[float] = []
        n_done_endpoint = 0

        for repeat, fold, test_papers in iter_folds(splits):
            train, test = partition(records, test_papers)
            if not test:
                # The shared split can leave an endpoint absent from a fold (four
                # conversion folds in v0.0.1). There is nothing to fit or score there.
                continue
            if limit_folds is not None and n_done_endpoint >= limit_folds:
                break
            if {row["paper_id"] for row in train} & test_papers:
                raise ValidationError("leakage: a test paper also appears in training")
            n_done += 1
            n_done_endpoint += 1

            started = time.perf_counter()
            model = module.train(training_view(train), [])
            elapsed = time.perf_counter() - started
            train_times.append(elapsed)
            if elapsed > float(config["limits"]["train_seconds_per_fold"]):
                raise ValidationError(
                    f"training budget exceeded for {endpoint} repeat {repeat} "
                    f"fold {fold}: {elapsed:.1f}s")

            started = time.perf_counter()
            fold_rows: list[dict[str, Any]] = []
            for row in test:
                sample = prediction_view(row)
                raw = module.predict(model, sample)
                pred = validate_prediction(raw)
                if not prediction_min <= pred <= prediction_max:
                    raise ValidationError(
                        f"prediction {pred} outside "
                        f"[{prediction_min}, {prediction_max}]")
                item = {
                    "id": row["id"], "paper_id": row["paper_id"],
                    "repeat": repeat, "fold": fold, "endpoint": endpoint,
                    "source": row.get("source"), "polymer": row.get("polymer"),
                    "y_true": float(row["degradation_percent"]), "pred": pred,
                }
                fold_rows.append(item)
                predictions.append(item)
            predict_times.append(time.perf_counter() - started)
            per_repeat.setdefault(repeat, []).extend(fold_rows)

            raw_selection = (model.get("selection", {})
                             if isinstance(model, dict) else {})
            selection = raw_selection if isinstance(raw_selection, dict) else {}
            outer_train = {row["paper_id"] for row in train}
            for inner in selection.get("inner_folds", []):
                fit_papers = set(inner["training_papers"])
                val_papers = set(inner["validation_papers"])
                if (fit_papers & val_papers
                        or not (fit_papers | val_papers) <= outer_train
                        or (fit_papers | val_papers) & test_papers):
                    raise ValidationError(
                        f"inner validation for {endpoint} repeat {repeat} fold "
                        f"{fold} crosses the outer split")
            fold_selection.append({
                "repeat": repeat, "fold": fold,
                "train_seconds": round(elapsed, 4),
                "selected": model.get("selected") if isinstance(model, dict) else None,
                "selection": selection,
            })

            fold_y = np.array([r["y_true"] for r in fold_rows], dtype=float)
            fold_p = np.array([r["pred"] for r in fold_rows], dtype=float)
            m = degradation_metrics(
                fold_y, fold_p, [r["paper_id"] for r in fold_rows])
            all_fold_metrics.append({
                "endpoint": endpoint, "repeat": repeat, "fold": fold,
                "n_train": len(train), "n_test": len(test),
                "train_seconds": round(elapsed, 4),
                "predict_seconds": round(predict_times[-1], 4),
                "mae": round(m["mae"], 6), "rmse": round(m["rmse"], 6),
                "score": round(m["score"], 6),
            })
            if verbose:
                print(f"  {endpoint} repeat {repeat} fold {fold}: "
                      f"{len(train):>4} train / {len(test):>3} test, "
                      f"selected {fold_selection[-1]['selected']}", flush=True)

        if not per_repeat:
            raise ValidationError(f"no predictions produced for {endpoint}")

        per_repeat_metrics: list[dict[str, Any]] = []
        for repeat in sorted(per_repeat):
            out = per_repeat[repeat]
            m = degradation_metrics(
                [r["y_true"] for r in out], [r["pred"] for r in out],
                [r["paper_id"] for r in out])
            m["repeat"] = repeat
            per_repeat_metrics.append(m)

        counts = {paper: sum(row["paper_id"] == paper for row in records)
                  for paper in {row["paper_id"] for row in records}}
        endpoint_results[endpoint] = {
            "metrics": _summary(per_repeat_metrics),
            "n_records": len(records),
            "n_papers": len(counts),
            "largest_paper_fraction": max(counts.values()) / len(records),
            "exploratory": len(counts) < 20,
            "evaluations_run": len(fold_selection),
            "expected_evaluations": endpoint_expected[endpoint],
            "empty_folds": empty_folds[endpoint],
            "train_seconds_mean": round(float(np.mean(train_times)), 4),
            "predict_seconds_mean": round(float(np.mean(predict_times)), 4),
            "per_repeat": per_repeat_metrics,
            "predictions": predictions,
            "fold_selection": fold_selection,
        }
        all_predictions.extend(predictions)
        all_train_times.extend(train_times)
        all_predict_times.extend(predict_times)

    if not all_predictions:
        raise ValidationError("no predictions were produced")

    canonical = CATALOG.resolve(model_dir.name)
    catalog_entry = CATALOG.entry(canonical, task=TASK) or {}
    status = "completed" if n_done >= expected else "partial"
    metrics = {
        "endpoints": {name: item["metrics"]
                      for name, item in endpoint_results.items()},
        "n_samples_per_repeat": int(sum(
            item["per_repeat"][0]["n_records"]
            for item in endpoint_results.values())),
        "train_seconds": round(float(np.mean(all_train_times)), 3),
        "predict_seconds": round(float(np.mean(all_predict_times)), 3),
        "peak_memory_mb": peak_memory_mb(),
        "combined_endpoint_scores": False,
    }

    result = {
        "submission": {
            "directory": canonical,
            "name": (catalog_entry.get("display_name")
                     or meta.get("display_name") or meta["name"]),
            "version": meta.get("version"),
            "author": meta.get("author"),
            "affiliation": meta.get("affiliation"),
            "description": (catalog_entry.get("description")
                            or meta.get("description")),
            "architecture": (catalog_entry.get("architecture")
                             or meta.get("architecture")),
            "inputs": (catalog_entry.get("inputs") or meta.get("inputs")),
            "prediction": (catalog_entry.get("prediction")
                           or meta.get("prediction")),
            "limitations": (catalog_entry.get("limitations")
                            or meta.get("limitations")),
            "github_url": meta.get("github_url"),
            "publication_url": meta.get("publication_url"),
            "license": meta.get("license"),
            "external_data": meta.get("external_data", []),
            "pretrained_models": meta.get("pretrained_models", []),
        },
        "evaluation": {
            "task": TASK,
            "namespace": "master",
            "results_version": RESULTS_VERSION,
            "dataset_version": DATASET_VERSION,
            "dataset_path": MASTER.relative_to(ROOT).as_posix(),
            "view": VIEW_PATH.relative_to(MASTER).as_posix(),
            "protocol_version": PROTOCOL_VERSION,
            "split": SPLIT_NAME,
            "splits_path": SPLIT_FILE.relative_to(ROOT).as_posix(),
            "n_repeats": splits["n_repeats"],
            "n_folds": splits["n_folds"],
            "evaluations_run": n_done,
            "expected_evaluations": expected,
            "fold_coverage": {
                "expected_per_endpoint": endpoint_expected,
                "empty_folds": empty_folds,
                "note": ("Folds with no labels for an endpoint are not fitted; every "
                         "endpoint still covers all of its papers in every repeat."),
            },
            "prediction": {"min": prediction_min, "max": prediction_max,
                           "unit": "percentage_points"},
            "score": {"formula": "100 - MAE", "unit": "percentage_points",
                      "combine_endpoints": False},
            "evaluated_utc": datetime.now(timezone.utc).strftime(
                "%Y-%m-%dT%H:%M:%SZ"),
            "evaluator_commit": git_commit(ROOT),
            "dataset_sha256": _sha256_file(VIEW_PATH),
            "dataset_fingerprint": dataset_fingerprint(),
            "splits_sha256": _sha256_file(SPLIT_FILE),
            "input_schema_sha256": _sha256_file(SCHEMA_PATH),
            "model_sha256": _sha256_file(model_dir / "model.py"),
            "test_ids_sha256": fold_signature(rows, splits),
            "status": status,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "coverage": audit,
            "leakage_checks": {
                "paper_disjoint": True,
                "outcome_fields_stripped": True,
                "endpoint_absent_from_inputs": True,
                "inner_validation_inside_training_papers": True,
            },
        },
        "metrics": json_safe(metrics),
        "endpoints": json_safe(endpoint_results),
        "fold_metrics": json_safe(all_fold_metrics),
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
            "views": [VIEW_PATH.relative_to(ROOT).as_posix()],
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
            "endpoints": config["task"]["endpoints"],
            "separate_endpoint_models": True,
            "prediction": {"min": config["task"]["prediction_min"],
                           "max": config["task"]["prediction_max"]},
            "inputs": list(json.loads(SCHEMA_PATH.read_text())["input_fields"]),
        },
    }


def run_one(spec: str, limit_folds: int | None, out: Path | None,
            track: bool, verbose: bool, overwrite: bool = False) -> dict[str, Any]:
    model_dir = resolve_model_dir(spec)
    model_id = CATALOG.resolve(model_dir.name)
    default_out = out is None
    if out is None:
        folder = "smoke" if limit_folds is not None else "models"
        out = (ROOT / "results" / "biodegradation" / RESULTS_VERSION
               / folder / f"{model_id}.json")
    if out.exists() and not overwrite:
        raise SystemExit(
            f"refusing to overwrite existing result {out}; "
            "pass --overwrite to replace it")
    result = evaluate_degradation_model(
        model_dir, limit_folds=limit_folds, verbose=verbose)
    partial = result["evaluation"]["status"] != "completed"

    if default_out and partial and out.parent.name != "smoke":
        out = (ROOT / "results" / "biodegradation" / RESULTS_VERSION / "smoke"
               / f"{model_id}.json")
        if out.exists() and not overwrite:
            raise SystemExit(
                f"refusing to overwrite existing result {out}; "
                "pass --overwrite to replace it")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")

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
        log(run_path, "endpoint scores: " + ", ".join(
            f"{name}={item['metrics']['score']:.3f}"
            for name, item in result["endpoints"].items()))
        entry = tracking.finalize_run(
            run_path,
            result=result,
            metrics=result["metrics"],
            predictions=[p for item in result["endpoints"].values()
                         for p in item["predictions"]],
            fold_metrics=result["fold_metrics"],
            model_source=model_dir,
            dataset_version=DATASET_VERSION,
            protocol_version=PROTOCOL_VERSION,
            results_version=RESULTS_VERSION,
        )

    print(f"\n{result['submission']['name']}  ({DATASET_VERSION}, {SPLIT_NAME}, "
          f"{result['evaluation']['evaluations_run']}/"
          f"{result['evaluation']['expected_evaluations']} evaluations)")
    for name, item in result["endpoints"].items():
        m = item["metrics"]
        r2 = "n/a" if m["r2"] is None else f"{m['r2']:.3f}"
        print(f"  {name:<26} score {m['score']:.2f}  MAE {m['mae']:.3f}  "
              f"RMSE {m['rmse']:.3f}  R2 {r2}")
    print(f"  train / predict     {result['metrics']['train_seconds']:.1f}s / "
          f"{result['metrics']['predict_seconds']:.1f}s")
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
                    help="result JSON path "
                         "(default: results/biodegradation/v0.0.11/models/<id>.json)")
    ap.add_argument("--no-track", action="store_true",
                    help="write the result JSON but do not create a tracked run")
    ap.add_argument("--overwrite", action="store_true",
                    help="replace an existing result file (refused by default)")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    specs = (CATALOG.active_ids(TASK, DATASET_VERSION)
             if args.model == "active" else [args.model])
    if len(specs) > 1 and args.out is not None:
        ap.error("--out names one result file; use --model for a single model")
    for spec in specs:
        run_one(spec, args.limit_folds, args.out, not args.no_track,
                verbose=not args.quiet, overwrite=args.overwrite)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
