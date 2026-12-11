"""Train, evaluate and record one lightweight baseline on the unified dataset.

    .venv/bin/python scripts/run.py --task temperature
    .venv/bin/python scripts/run.py --task ph
    .venv/bin/python scripts/run.py --task degradation

Every invocation gets a fresh ``runs/<task>/<UTC timestamp>_<random>/`` directory with
``config.yaml``, ``metadata.json``, ``metrics.json``, ``predictions.parquet``,
``fold_metrics.csv``, ``run.log`` and ``model/`` (source snapshot plus the fitted
fold/final tables). The run only becomes visible in ``runs/registry.json`` and
``runs/latest.json`` after it validates, via ``src.tracking.finalize_run``.

Evaluation uses the shared paper-level split in
``data/master/v0.0.1/splits/cross_paper.json``: whole papers are held out, never just
records, and every task is restricted to the papers that carry its labels. Inputs are
enzyme identity (or the confirmed sequence digest) and polymer only; labels,
provenance, paper ids and assay outcomes never reach the model.
"""
from __future__ import annotations

import argparse
import json
import math
import resource
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from scripts import baseline_models as B  # noqa: E402
from src import tracking  # noqa: E402
from src.benchmark import biodegradation as BIO  # noqa: E402
from src.benchmark import metrics as M  # noqa: E402
from src.benchmark import scoring  # noqa: E402
from src.benchmark.ph_task import (  # noqa: E402
    compute_ph_activity_metrics,
    compute_ph_regression_metrics,
    load_ph_curves,
    ph_activity_score,
)

MODEL_NAME = "identity_polymer_baseline"
MASTER_VERSION = "v0.0.1"
MASTER = ROOT / "data" / "master" / MASTER_VERSION
DATASET_VERSION = MASTER_VERSION
RESULTS_VERSIONS = {
    "temperature": "v0.0.14",
    "ph": "v0.0.14",
    "degradation": "v0.0.14",
}
PROTOCOLS = {
    "temperature": "v1.0",
    "ph": "ph_v0.5",
    "degradation": "biodegradation_v0.2",
}
VIEW_FILES = {
    "temperature": ("views/temperature/optimal_temperature.jsonl",),
    "ph": ("views/ph/optimal_ph.jsonl",),
    "degradation": ("views/degradation/measurements.jsonl",),
}
SPLIT_FILE = MASTER / "splits" / "cross_paper.json"
CONFIG_FILES = {
    "temperature": ROOT / "configs" / "config.yaml",
    "ph": ROOT / "configs" / "ph_config.yaml",
    "degradation": ROOT / "configs" / "biodegradation_config.yaml",
}


# --------------------------------------------------------------------------- utilities
def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open() as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_config(task: str) -> dict[str, Any]:
    return yaml.safe_load(CONFIG_FILES[task].read_text())


def load_rows(task: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name in VIEW_FILES[task]:
        rows.extend(read_jsonl(MASTER / name))
    return rows


def load_splits() -> dict[str, Any]:
    return json.loads(SPLIT_FILE.read_text())


def iter_folds(splits: dict[str, Any]):
    for repeat in splits["repeats"]:
        for fold in repeat["folds"]:
            yield int(repeat["repeat"]), int(fold["fold"]), set(fold["test_papers"])


def partition(rows: list[dict[str, Any]], test_papers: set[str]
              ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train = [row for row in rows if row["paper_id"] not in test_papers]
    test = [row for row in rows if row["paper_id"] in test_papers]
    train_papers = {row["paper_id"] for row in train}
    if train_papers & test_papers:
        raise AssertionError("leakage: a test paper also appears in training")
    if {row["paper_id"] for row in test} - test_papers:
        raise AssertionError("a test row belongs to a paper outside the held-out fold")
    return train, test


def peak_memory_mb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(usage / (1024 * 1024) if sys.platform == "darwin" else usage / 1024, 1)


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else None
    return value


def summarize(per_repeat: list[dict[str, Any]], skip: tuple[str, ...] = ("repeat",)
              ) -> dict[str, Any]:
    keys = [
        key for key, value in per_repeat[0].items()
        if isinstance(value, (int, float, np.integer, np.floating))
        and key not in skip
    ]
    out: dict[str, Any] = {}
    for key in keys:
        mean, spread = M.mean_and_spread(per_repeat, key)
        out[key] = round(float(mean), 6)
        out[f"{key}_sd"] = round(float(spread), 6)
    return json_safe(out)


def log(run_path: Path, message: str) -> None:
    stamp = tracking.utc_now()
    line = f"[{stamp}] {message}"
    print(line, flush=True)
    with (run_path / "run.log").open("a") as fh:
        fh.write(line + "\n")


# ------------------------------------------------------------------------- task loops
def _fold_times(train_rows: int, test_rows: int) -> dict[str, Any]:
    return {"n_train": train_rows, "n_test": test_rows}


def evaluate_temperature(rows: list[dict[str, Any]], splits: dict[str, Any],
                         config: dict[str, Any], run_path: Path,
                         ) -> tuple[dict[str, Any], list[dict[str, Any]],
                                    list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    task_cfg, ev = config["task"], config["evaluation"]
    grid = [float(g) for g in task_cfg["temperature_grid"]]
    tolerance = float(ev["tolerance_c"])
    secondary = float(ev["secondary_tolerance_c"])
    groups = config["macro_groups"]

    per_repeat: dict[int, list[dict[str, Any]]] = {}
    predictions: list[dict[str, Any]] = []
    fold_metrics: list[dict[str, Any]] = []
    fold_models: dict[str, Any] = {}
    train_times: list[float] = []
    predict_times: list[float] = []

    for repeat, fold, test_papers in iter_folds(splits):
        train, test = partition(rows, test_papers)
        if not test:
            continue
        started = time.perf_counter()
        model = B.fit_temperature(train)
        train_times.append(time.perf_counter() - started)
        fold_models[f"r{repeat}f{fold}"] = model

        started = time.perf_counter()
        fold_rows = []
        for row in test:
            pred = B.predict_temperature(model, B.sample_view(row))
            fold_rows.append({
                "id": row["id"], "paper_id": row["paper_id"],
                "repeat": repeat, "fold": fold, "polymer": row.get("polymer"),
                "label_source": row.get("label_source"),
                "y_true": float(row["best_temperature"]), "pred": list(pred),
            })
        predict_times.append(time.perf_counter() - started)
        per_repeat.setdefault(repeat, []).extend(fold_rows)
        predictions.extend(fold_rows)
        fold_metrics.append({
            "repeat": repeat, "fold": fold,
            **_fold_times(len(train), len(test)),
            "train_seconds": round(train_times[-1], 4),
            "predict_seconds": round(predict_times[-1], 4),
        })
        log(run_path, f"repeat {repeat} fold {fold}: {len(train)} train / "
                      f"{len(test)} test optimal records")

    repeat_metrics = []
    for repeat in sorted(per_repeat):
        out = per_repeat[repeat]
        y = np.array([r["y_true"] for r in out], dtype=float)
        p = np.array([r["pred"] for r in out], dtype=float)
        m = M.compute_all(y, p, tolerance, secondary, groups)
        m["repeat"] = repeat
        repeat_metrics.append(m)
    summary = summarize(repeat_metrics, skip=("repeat", "n_samples"))
    summary["openplastic_score"] = scoring.openplastic_score(
        summary, config["score"]["weights"], config["score"]["scale"])
    summary["n_samples_per_repeat"] = int(repeat_metrics[0]["n_samples"])
    summary["train_seconds"] = round(float(np.mean(train_times)), 3)
    summary["predict_seconds"] = round(float(np.mean(predict_times)), 3)
    summary["peak_memory_mb"] = peak_memory_mb()
    summary["model"] = {
        "grid": grid, "tolerance": tolerance, "tiers": list(B.TIERS),
        "selection": "most_specific",
        "inputs": list(B.SAMPLE_FIELDS),
    }
    final_model = B.fit_temperature(rows)
    return (json_safe(summary), predictions, fold_metrics, fold_models, final_model)


def _master_ph_curves(rows: list[dict[str, Any]]) -> dict[str, tuple[list[float], list[float]]]:
    """Measured activity-vs-pH curves, used only for scoring, never as input."""
    pazy = load_ph_curves()
    curves: dict[str, tuple[list[float], list[float]]] = {}
    for row in rows:
        source = row.get("label_source")
        if source == "B_plasticdb_series":
            prov = row.get("provenance") or {}
            phs, vals = prov.get("experiment_ph_values"), prov.get("experiment_mean_values")
            if phs and vals and len(phs) == len(vals) and len(phs) >= 2:
                curves[row["id"]] = ([float(p) for p in phs], [float(v) for v in vals])
        elif source == "C_pazy_series":
            curve = pazy.get(row.get("experiment_id"))
            if curve is not None:
                curves[row["id"]] = curve
    return curves


def evaluate_ph(rows: list[dict[str, Any]], splits: dict[str, Any],
                config: dict[str, Any], run_path: Path,
                ) -> tuple[dict[str, Any], list[dict[str, Any]],
                           list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    per_repeat: dict[int, list[dict[str, Any]]] = {}
    predictions: list[dict[str, Any]] = []
    fold_metrics: list[dict[str, Any]] = []
    fold_models: dict[str, Any] = {}
    train_times: list[float] = []
    predict_times: list[float] = []
    curves = _master_ph_curves(rows)

    for repeat, fold, test_papers in iter_folds(splits):
        train, test = partition(rows, test_papers)
        if not test:
            continue
        started = time.perf_counter()
        model = B.fit_ph(train)
        train_times.append(time.perf_counter() - started)
        fold_models[f"r{repeat}f{fold}"] = model

        started = time.perf_counter()
        fold_rows = []
        for row in test:
            pred = B.predict_ph(model, B.sample_view(row))
            fold_rows.append({
                "id": row["id"], "paper_id": row["paper_id"],
                "repeat": repeat, "fold": fold, "polymer": row.get("polymer"),
                "label_source": row.get("label_source"),
                "y_true": float(row["best_ph"]), "pred": float(pred),
            })
        predict_times.append(time.perf_counter() - started)
        per_repeat.setdefault(repeat, []).extend(fold_rows)
        predictions.extend(fold_rows)
        fold_metrics.append({
            "repeat": repeat, "fold": fold,
            **_fold_times(len(train), len(test)),
            "train_seconds": round(train_times[-1], 4),
            "predict_seconds": round(predict_times[-1], 4),
        })
        log(run_path, f"repeat {repeat} fold {fold}: {len(train)} train / "
                      f"{len(test)} test pH records")

    regression: list[dict[str, Any]] = []
    activity: list[dict[str, Any]] = []
    scores: list[float] = []
    for repeat in sorted(per_repeat):
        out = per_repeat[repeat]
        y = np.array([r["y_true"] for r in out], dtype=float)
        p = np.array([r["pred"] for r in out], dtype=float)
        reg = compute_ph_regression_metrics(y, p, config)
        reg["repeat"] = repeat
        regression.append(reg)
        act = compute_ph_activity_metrics(
            [{"id": r["id"], "paper_id": r["paper_id"],
              "label_source": r["label_source"], "pred": r["pred"]} for r in out],
            curves)
        act["repeat"] = repeat
        activity.append(act)
        scores.append(ph_activity_score(act))

    reg_summary = summarize(regression, skip=("repeat", "n_samples"))
    reg_summary["n_samples_per_repeat"] = int(regression[0]["n_samples"])
    act_summary = summarize(activity, skip=("repeat", "retention_per_paper",
                                            "retention_per_label_source"))
    act_summary["macro_retention_sd_papers"] = round(
        float(np.mean([a["macro_retention_sd_papers"] for a in activity])), 6)
    metrics = {
        **reg_summary,
        "openplastic_score": round(float(np.mean(scores)), 4),
        "regression": reg_summary,
        "activity": act_summary,
        "n_samples_per_repeat": int(regression[0]["n_samples"]),
        "train_seconds": round(float(np.mean(train_times)), 3),
        "predict_seconds": round(float(np.mean(predict_times)), 3),
        "peak_memory_mb": peak_memory_mb(),
        "model": {
            "tiers": list(B.TIERS), "selection": "most_specific",
            "inputs": list(B.SAMPLE_FIELDS),
            "prediction": "continuous pH in [0, 14]",
        },
    }
    final_model = B.fit_ph(rows)
    return (json_safe(metrics), predictions, fold_metrics, fold_models, final_model)


def evaluate_degradation(rows: list[dict[str, Any]], splits: dict[str, Any],
                         config: dict[str, Any], run_path: Path,
                         ) -> tuple[dict[str, Any], list[dict[str, Any]],
                                    list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    endpoints = list(config["task"]["endpoints"])
    per_repeat: dict[int, dict[str, list[dict[str, Any]]]] = {}
    predictions: list[dict[str, Any]] = []
    fold_metrics: list[dict[str, Any]] = []
    fold_models: dict[str, Any] = {}
    train_times: list[float] = []
    predict_times: list[float] = []

    for repeat, fold, test_papers in iter_folds(splits):
        train, test = partition(rows, test_papers)
        if not test:
            continue
        started = time.perf_counter()
        model = B.fit_degradation(train)
        train_times.append(time.perf_counter() - started)
        fold_models[f"r{repeat}f{fold}"] = model

        started = time.perf_counter()
        fold_rows: dict[str, list[dict[str, Any]]] = {}
        for row in test:
            endpoint = row["endpoint"]
            if endpoint not in endpoints:
                raise ValueError(f"unexpected degradation endpoint {endpoint!r}")
            pred = B.predict_degradation(model, B.sample_view(row), endpoint)
            out = {
                "id": row["id"], "paper_id": row["paper_id"],
                "repeat": repeat, "fold": fold, "endpoint": endpoint,
                "source": row.get("source"), "polymer": row.get("polymer"),
                "y_true": float(row["degradation_percent"]), "pred": float(pred),
            }
            fold_rows.setdefault(endpoint, []).append(out)
            predictions.append(out)
        predict_times.append(time.perf_counter() - started)

        fold_metric: dict[str, Any] = {
            "repeat": repeat, "fold": fold,
            **_fold_times(len(train), len(test)),
            "train_seconds": round(train_times[-1], 4),
            "predict_seconds": round(predict_times[-1], 4),
        }
        for endpoint in endpoints:
            bucket = fold_rows.get(endpoint, [])
            for row in bucket:
                per_repeat.setdefault(repeat, {}).setdefault(endpoint, []).append(row)
            if bucket:
                m = BIO.metrics([r["y_true"] for r in bucket],
                                [r["pred"] for r in bucket],
                                [r["paper_id"] for r in bucket])
                fold_metric[f"{endpoint}_mae"] = round(m["mae"], 4)
        fold_metrics.append(fold_metric)
        log(run_path, f"repeat {repeat} fold {fold}: {len(train)} train / "
                      f"{len(test)} test measurements")

    endpoint_metrics: dict[str, Any] = {}
    for endpoint in endpoints:
        per_ep: list[dict[str, Any]] = []
        for repeat in sorted(per_repeat):
            out = per_repeat[repeat].get(endpoint, [])
            if not out:
                continue
            m = BIO.metrics([r["y_true"] for r in out],
                            [r["pred"] for r in out],
                            [r["paper_id"] for r in out])
            m["repeat"] = repeat
            per_ep.append(m)
        summary = summarize(per_ep)
        summary["score"] = round(100.0 - float(summary["mae"]), 4)
        summary["n_records_per_repeat"] = int(per_ep[0]["n_records"])
        summary["n_papers_per_repeat"] = int(per_ep[0]["n_papers"])
        endpoint_metrics[endpoint] = summary

    weights = dict(config["score"]["weights"])
    degradation_index = float(sum(weights[endpoint] *
                                  endpoint_metrics[endpoint]["score"]
                                  for endpoint in endpoints))
    metrics = {
        "degradation_index": round(degradation_index, 4),
        "overall_score": round(degradation_index, 4),
        "score": round(degradation_index, 4),
        "weights": weights,
        "formula": config["score"]["formula"],
        "endpoints": endpoint_metrics,
        "n_samples_per_repeat": int(sum(
            m["n_records_per_repeat"] for m in endpoint_metrics.values())),
        "train_seconds": round(float(np.mean(train_times)), 3),
        "predict_seconds": round(float(np.mean(predict_times)), 3),
        "peak_memory_mb": peak_memory_mb(),
        "model": {
            "tiers": list(B.TIERS), "selection": "most_specific",
            "inputs": list(B.SAMPLE_FIELDS),
            "endpoints": endpoints, "endpoint_aware_training": True,
            "separate_endpoint_models": False,
        },
    }
    final_model = B.fit_degradation(rows)
    return (json_safe(metrics), predictions, fold_metrics, fold_models, final_model)


EVALUATORS: dict[str, Callable[..., Any]] = {
    "temperature": evaluate_temperature,
    "ph": evaluate_ph,
    "degradation": evaluate_degradation,
}


# ------------------------------------------------------------------------------ main
def save_model_artifacts(run_path: Path, task: str, fold_models: dict[str, Any],
                         final_model: dict[str, Any]) -> tuple[Path, dict[str, Any]]:
    model_dir = run_path / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    source = ROOT / "scripts" / "baseline_models.py"
    shutil.copyfile(source, model_dir / "baseline_models.py")
    B.save_model(model_dir / "final_model.json.gz", final_model)
    B.save_model(model_dir / "fold_models.json.gz", fold_models)
    (model_dir / "README.md").write_text(
        f"# {MODEL_NAME} ({task})\n\n"
        "Fitted tables for the identity/sequence + polymer baseline.\n\n"
        "- `final_model.json.gz` - fit on every label of this task, for local inference\n"
        "  (`scripts/predict.py`); it is not used for any reported metric.\n"
        "- `fold_models.json.gz` - one fitted model per shared split fold, keyed\n"
        "  `r<repeat>f<fold>`; these produced `predictions.parquet`.\n"
        "- `baseline_models.py` - exact inference code snapshot.\n"
        "- `manifest.json` - sha256 of every artifact.\n")
    manifest = B.write_manifest(model_dir, source="scripts/baseline_models.py")
    return model_dir, manifest


def run_task(task: str) -> dict[str, Any]:
    config = load_config(task)
    splits = load_splits()
    rows = load_rows(task)
    labelled = [row for row in rows if row.get("paper_id")]

    command = " ".join([sys.executable, *sys.argv])
    run_config = {
        "model": MODEL_NAME,
        "task": task,
        "dataset": {
            "namespace": "master",
            "version": MASTER_VERSION,
            "path": MASTER.relative_to(ROOT).as_posix(),
            "views": list(VIEW_FILES[task]),
        },
        "split": {
            "name": splits["split_name"],
            "path": SPLIT_FILE.relative_to(ROOT).as_posix(),
            "group_by": splits["group_by"],
            "n_repeats": splits["n_repeats"],
            "n_folds": splits["n_folds"],
            "base_seed": splits["base_seed"],
        },
        "protocol_version": PROTOCOLS[task],
        "results_version": RESULTS_VERSIONS[task],
        "parameters": {
            "tier_order": list(B.TIERS),
            "selection": "most_specific",
            "inputs": list(B.SAMPLE_FIELDS),
            "temperature_grid": config["task"].get("temperature_grid"),
            "temperature_tolerance": config.get("evaluation", {}).get("tolerance_c"),
            "ph_prediction": config["task"].get("prediction"),
            "degradation_endpoints": config["task"].get("endpoints"),
        },
    }
    run_path = tracking.create_run(task, MODEL_NAME, run_config, command=command)
    log(run_path, f"task={task} dataset={MASTER_VERSION} split={splits['split_name']} "
                  f"{splits['n_repeats']}x{splits['n_folds']} rows={len(labelled)}")

    try:
        metrics, predictions, fold_metrics, fold_models, final_model = EVALUATORS[task](
            labelled, splits, config, run_path)
        if not predictions:
            raise RuntimeError("no predictions produced")
        expected = {
            "temperature": sum(1 for r in labelled if r.get("best_temperature") is not None),
            "ph": sum(1 for r in labelled if r.get("best_ph") is not None),
            "degradation": sum(1 for r in labelled
                               if r.get("degradation_percent") is not None),
        }[task] * splits["n_repeats"]
        if len(predictions) != expected:
            raise RuntimeError(
                f"expected {expected} out-of-fold predictions, got {len(predictions)}")
        save_model_artifacts(run_path, task, fold_models, final_model)
        log(run_path, f"metrics: openplastic_score={metrics.get('openplastic_score')} "
                      f"endpoints={list(metrics.get('endpoints', {}))}")
        entry = tracking.finalize_run(
            run_path,
            result={"submission": {"name": MODEL_NAME, "task": task,
                                   "description": "identity/sequence + polymer tiers"}},
            metrics=metrics,
            predictions=predictions,
            fold_metrics=fold_metrics,
            dataset_version=DATASET_VERSION,
            protocol_version=PROTOCOLS[task],
            results_version=RESULTS_VERSIONS[task],
        )
    except Exception as exc:
        tracking.fail_run(run_path, f"{type(exc).__name__}: {exc}")
        raise

    print(json.dumps({"run_id": entry["run_id"], "task": task,
                      "path": entry["path"], "metrics": entry["metrics"]}, indent=2))
    return entry


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=sorted(EVALUATORS))
    args = parser.parse_args()
    run_task(args.task)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
