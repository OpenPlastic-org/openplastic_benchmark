"""Evaluate canonical endpoint-aware degradation models on unified Data 2.0.

The unified master dataset carries every degradation label and the shared paper-level
split that temperature and pH also use. This runner applies the
``biodegradation_v0.2`` protocol:

  * one model is trained per fold with all endpoints; endpoint identity is preserved in
    the training records but is never a prediction-time feature;
  * the held-out record's endpoint is passed separately to ``predict()`` as the task
    selector (the same routing the old separate per-endpoint fit performed);
  * the model receives ONE headline score, the Degradation Index:
    45% mass-loss score + 45% depolymerization score + 10% conversion score, where each
    endpoint score is ``100 - MAE``. Raw percentage labels are never pooled.

Endpoint metrics, predictions and fold audits stay in the result file for model details.
The older ``biodegradation_v0.1`` result files in ``v0.1.0`` and ``v0.0.11`` remain
valid and are verified against their own declared protocol.

Examples
--------
    .venv/bin/python scripts/evaluate_unified_degradation.py \
        --model biodegradation_baseline_polymer_only
    .venv/bin/python scripts/evaluate_unified_degradation.py --model active
    .venv/bin/python scripts/evaluate_unified_degradation.py \
        --model biodegradation_reg_kernel --limit-folds 1 \
        --no-track --out runs/_smoke/biodegradation_reg_kernel.json

A full run writes ``results/biodegradation/v0.0.14/models/<canonical_id>.json`` (the
input used by ``scripts/make_biodegradation_leaderboard.py``) and, unless
``--no-track`` is given, a tracked run under ``runs/degradation/``. A ``--limit-folds``
run is marked partial and writes under ``results/biodegradation/v0.0.14/smoke/`` so it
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
    endpoint_weights,
    metrics as degradation_metrics,
    prediction_view,
    training_view,
    validate_prediction,
    weighted_index,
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
RESULTS_VERSION = "v0.0.14"
DATASET_VERSION = MASTER_VERSION
SPLIT_NAME = "cross_paper"
VIEW_PATH = MASTER / "views/degradation/measurements.jsonl"
SCHEMA_PATH = MASTER / "views/degradation/feature_schema.json"
CONFIG = load_config(TASK)
PROTOCOL_VERSION = CONFIG["protocol_version"]
WEIGHTS = endpoint_weights(CONFIG)
FORMULA = CONFIG["score"]["formula"]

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
    sample = prediction_view(rows[0])
    train_row = training_view([rows[0]])[0]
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
        "endpoint_absent_from_inputs": not forbidden and "endpoint" not in sample,
        "endpoint_preserved_for_training": "endpoint" in train_row,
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


def _endpoint_selection(raw: Any, endpoint: str,
                        endpoints: list[str]) -> dict[str, Any]:
    """Normalise a flat or endpoint-keyed selection report for one endpoint."""
    if not isinstance(raw, dict):
        return {}
    if endpoint in raw and isinstance(raw[endpoint], dict):
        return raw[endpoint]
    if set(raw) & set(endpoints):
        return {}
    return raw


def _endpoint_selected(raw: Any, endpoint: str,
                       endpoints: list[str]) -> Any:
    if isinstance(raw, dict) and endpoint in raw:
        return raw[endpoint]
    if isinstance(raw, dict) and set(raw) & set(endpoints):
        return None
    return raw


def _repeat_index(per_repeat: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Weighted Degradation Index for each repeat, from endpoint scores only."""
    by_repeat: dict[int, dict[str, float]] = {}
    for metric in per_repeat:
        by_repeat.setdefault(int(metric["repeat"]), {})[
            metric["endpoint"]] = float(metric["score"])
    rows = []
    for repeat in sorted(by_repeat):
        scores = by_repeat[repeat]
        if set(scores) != set(WEIGHTS):
            continue
        rows.append({"repeat": repeat, "endpoints": scores,
                     "degradation_index": round(weighted_index(scores, WEIGHTS), 6)})
    return rows


def evaluate_degradation_model(model_dir: Path, limit_folds: int | None = None,
                               verbose: bool = True) -> dict[str, Any]:
    validate_structure(model_dir)
    meta = validate_metadata(model_dir)
    module = load_model_module(model_dir)

    config = CONFIG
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
    if not audit["endpoint_preserved_for_training"]:
        raise ValidationError("training records lost the endpoint identity")

    missing = [endpoint for endpoint in endpoints
               if not any(row["endpoint"] == endpoint for row in rows)]
    if missing:
        raise ValidationError(f"missing degradation endpoints: {missing}")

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
    expected_folds = sum(
        1 for _, _, test_papers in iter_folds(splits)
        if any(row["paper_id"] in test_papers for row in rows))

    per_repeat_endpoint: dict[str, dict[int, list[dict[str, Any]]]] = {
        endpoint: {} for endpoint in endpoints}
    predictions_by_endpoint: dict[str, list[dict[str, Any]]] = {
        endpoint: [] for endpoint in endpoints}
    fold_metrics: list[dict[str, Any]] = []
    fold_selection: dict[str, list[dict[str, Any]]] = {
        endpoint: [] for endpoint in endpoints}
    train_times: dict[str, list[float]] = {endpoint: [] for endpoint in endpoints}
    predict_times: dict[str, list[float]] = {endpoint: [] for endpoint in endpoints}
    all_train_times: list[float] = []
    folds_done = 0

    for repeat, fold, test_papers in iter_folds(splits):
        train, test = partition(rows, test_papers)
        if not test:
            continue
        if limit_folds is not None and folds_done >= limit_folds:
            break
        if {row["paper_id"] for row in train} & test_papers:
            raise ValidationError("leakage: a test paper also appears in training")
        folds_done += 1

        started = time.perf_counter()
        model = module.train(training_view(train), [])
        elapsed = time.perf_counter() - started
        all_train_times.append(elapsed)
        if elapsed > float(config["limits"]["train_seconds_per_fold"]):
            raise ValidationError(
                f"training budget exceeded for repeat {repeat} fold {fold}: "
                f"{elapsed:.1f}s")

        raw_selection = model.get("selection", {}) if isinstance(model, dict) else {}
        raw_selected = model.get("selected") if isinstance(model, dict) else None
        outer_train = {row["paper_id"] for row in train}
        selections = {
            endpoint: _endpoint_selection(raw_selection, endpoint, endpoints)
            for endpoint in endpoints
        }
        selected = {
            endpoint: _endpoint_selected(raw_selected, endpoint, endpoints)
            for endpoint in endpoints
        }
        for endpoint, selection in selections.items():
            for inner in selection.get("inner_folds", []):
                fit_papers = set(inner["training_papers"])
                val_papers = set(inner["validation_papers"])
                if (fit_papers & val_papers
                        or not (fit_papers | val_papers) <= outer_train
                        or (fit_papers | val_papers) & test_papers):
                    raise ValidationError(
                        f"inner validation for {endpoint} repeat {repeat} fold "
                        f"{fold} crosses the outer split")

        for endpoint in endpoints:
            endpoint_rows = [row for row in test if row["endpoint"] == endpoint]
            if not endpoint_rows:
                continue
            train_times[endpoint].append(elapsed)
            started = time.perf_counter()
            fold_rows: list[dict[str, Any]] = []
            for row in endpoint_rows:
                sample = prediction_view(row)
                raw = module.predict(model, sample, endpoint)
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
                predictions_by_endpoint[endpoint].append(item)
            predict_times[endpoint].append(time.perf_counter() - started)
            per_repeat_endpoint[endpoint].setdefault(repeat, []).extend(fold_rows)

            fold_y = np.array([r["y_true"] for r in fold_rows], dtype=float)
            fold_p = np.array([r["pred"] for r in fold_rows], dtype=float)
            m = degradation_metrics(
                fold_y, fold_p, [r["paper_id"] for r in fold_rows])
            fold_metrics.append({
                "endpoint": endpoint, "repeat": repeat, "fold": fold,
                "n_train": len(train), "n_test": len(endpoint_rows),
                "train_seconds": round(elapsed, 4),
                "predict_seconds": round(predict_times[endpoint][-1], 4),
                "mae": round(m["mae"], 6), "rmse": round(m["rmse"], 6),
                "score": round(m["score"], 6),
            })
            fold_selection[endpoint].append({
                "repeat": repeat, "fold": fold,
                "train_seconds": round(elapsed, 4),
                "selected": selected[endpoint],
                "selection": selections[endpoint],
            })
            if verbose:
                print(f"  {endpoint} repeat {repeat} fold {fold}: "
                      f"{len(train):>4} train / {len(endpoint_rows):>3} test, "
                      f"selected {selected[endpoint]}", flush=True)

    if folds_done == 0:
        raise ValidationError("no predictions were produced")

    endpoint_results: dict[str, Any] = {}
    endpoint_scores: dict[str, float] = {}
    for endpoint in endpoints:
        records = [row for row in rows if row["endpoint"] == endpoint]
        if not per_repeat_endpoint[endpoint]:
            raise ValidationError(f"no predictions produced for {endpoint}")
        per_repeat_metrics: list[dict[str, Any]] = []
        for repeat in sorted(per_repeat_endpoint[endpoint]):
            out = per_repeat_endpoint[endpoint][repeat]
            m = degradation_metrics(
                [r["y_true"] for r in out], [r["pred"] for r in out],
                [r["paper_id"] for r in out])
            m["repeat"] = repeat
            m["endpoint"] = endpoint
            per_repeat_metrics.append(m)

        counts = {paper: sum(row["paper_id"] == paper for row in records)
                  for paper in {row["paper_id"] for row in records}}
        summary = _summary(per_repeat_metrics)
        endpoint_scores[endpoint] = float(summary["score"])
        endpoint_results[endpoint] = {
            "metrics": summary,
            "n_records": len(records),
            "n_papers": len(counts),
            "largest_paper_fraction": max(counts.values()) / len(records),
            "exploratory": len(counts) < 20,
            "evaluations_run": len(fold_selection[endpoint]),
            "expected_evaluations": endpoint_expected[endpoint],
            "empty_folds": empty_folds[endpoint],
            "train_seconds_mean": round(float(np.mean(train_times[endpoint])), 4),
            "predict_seconds_mean": round(float(np.mean(predict_times[endpoint])), 4),
            "per_repeat": per_repeat_metrics,
            "predictions": predictions_by_endpoint[endpoint],
            "fold_selection": fold_selection[endpoint],
        }

    index = weighted_index(endpoint_scores, WEIGHTS)
    per_repeat_index = _repeat_index(
        [m for item in endpoint_results.values() for m in item["per_repeat"]])
    index_sd = (round(float(np.std([r["degradation_index"]
                                    for r in per_repeat_index], ddof=1)), 6)
                if len(per_repeat_index) > 1 else None)
    canonical = CATALOG.resolve(model_dir.name)
    catalog_entry = CATALOG.entry(canonical, task=TASK) or {}
    status = "completed" if folds_done >= expected_folds else "partial"
    metrics = {
        "degradation_index": round(index, 6),
        "degradation_index_sd": index_sd,
        "overall_score": round(index, 6),
        "score": round(index, 6),
        "weights": dict(WEIGHTS),
        "formula": FORMULA,
        "endpoint_scores": {name: round(value, 6)
                            for name, value in endpoint_scores.items()},
        "endpoints": {name: item["metrics"]
                      for name, item in endpoint_results.items()},
        "per_repeat": per_repeat_index,
        "n_samples_per_repeat": int(sum(
            item["per_repeat"][0]["n_records"]
            for item in endpoint_results.values())),
        "train_seconds": round(float(np.mean(all_train_times)), 3),
        "predict_seconds": round(float(np.mean(
            [value for values in predict_times.values() for value in values])), 3),
        "peak_memory_mb": peak_memory_mb(),
        "combined_endpoint_scores": True,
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
            "evaluations_run": folds_done,
            "expected_evaluations": expected_folds,
            "fold_coverage": {
                "expected_per_endpoint": endpoint_expected,
                "empty_folds": empty_folds,
                "note": ("One endpoint-aware model is fitted per fold. Folds with no "
                         "labels for an endpoint are still fitted (other endpoints) and "
                         "are reported as empty for that endpoint."),
            },
            "prediction": {"min": prediction_min, "max": prediction_max,
                           "unit": "percentage_points",
                           "endpoint_as_feature": False},
            "score": {
                "name": "Degradation Index",
                "formula": FORMULA,
                "weights": dict(WEIGHTS),
                "unit": "percent",
                "combine_endpoints": True,
                "definition": ("Weighted mean of the endpoint scores (100 - MAE); raw "
                               "percentage labels are never pooled across endpoints."),
            },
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
                "endpoint_preserved_for_training": True,
                "inner_validation_inside_training_papers": True,
            },
        },
        "score": {
            "name": "Degradation Index",
            "value": round(index, 6),
            "unit": "percent",
            "scale": 100,
            "formula": FORMULA,
            "weights": dict(WEIGHTS),
        },
        "metrics": json_safe(metrics),
        "endpoints": json_safe(endpoint_results),
        "fold_metrics": json_safe(fold_metrics),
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
            "endpoint_aware_training": True,
            "separate_endpoint_models": False,
            "score": config["score"],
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
                      f"model={model_id} protocol={PROTOCOL_VERSION}")
        log(run_path, f"degradation_index={result['score']['value']:.3f}; "
                      "endpoint scores: " + ", ".join(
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
          f"{result['evaluation']['expected_evaluations']} fold evaluations)")
    print(f"  Degradation Index   {result['score']['value']:.3f}  "
          f"(45/45/10)")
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
                    help="run only the first N fold evaluations (smoke test; never published)")
    ap.add_argument("--out", type=Path, default=None,
                    help="result JSON path "
                         "(default: results/biodegradation/v0.0.14/models/<id>.json)")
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
