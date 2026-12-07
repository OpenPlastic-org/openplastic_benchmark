"""Lightweight, file-based experiment tracking for every benchmark task.

A run is one immutable directory:

    runs/<task>/<UTC timestamp>_<random>/config.yaml
                                          metadata.json
                                          metrics.json
                                          predictions.parquet
                                          fold_metrics.csv       (when available)
                                          run.log
                                          model/                 (source snapshot)

Successful runs are added to ``runs/registry.json`` and can become ``runs/latest.json``
entries. A failed run is recorded too, but it never replaces the latest successful run.
Historical published results stay in ``results/`` and are imported as read-only legacy
metadata under ``runs/legacy/``.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import secrets
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "runs"
LEGACY_DIR = RUNS_DIR / "legacy"
REGISTRY_PATH = RUNS_DIR / "registry.json"
LATEST_PATH = RUNS_DIR / "latest.json"
TASKS = ("temperature", "ph", "degradation")
REQUIRED_ARTIFACTS = (
    "config.yaml", "metadata.json", "metrics.json", "predictions.parquet", "run.log",
)
RUN_ID_RE = re.compile(r"^\d{8}T\d{6}Z_[0-9a-f]{8}$")


class RunValidationError(ValueError):
    """A run directory is incomplete or inconsistent."""


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def project_version() -> str:
    path = ROOT / "VERSION"
    return path.read_text().strip() if path.exists() else "unknown"


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=False, allow_nan=False) + "\n"
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write(text)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def new_run_id(when: datetime | None = None, suffix: str | None = None) -> str:
    """UTC timestamp plus a random suffix; immutable and sortable."""
    moment = when or datetime.now(timezone.utc)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    stamp = moment.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}_{suffix or secrets.token_hex(4)}"


def run_dir(task: str, run_id: str) -> Path:
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r}; expected one of {TASKS}")
    return RUNS_DIR / task / run_id


def create_run(task: str, model: str, config: dict[str, Any],
               model_source: Path | str | None = None, command: str | None = None,
               run_id: str | None = None) -> Path:
    """Create a fresh run directory. Existing IDs are rejected, never overwritten."""
    import yaml

    if task not in TASKS:
        raise ValueError(f"unknown task {task!r}; expected one of {TASKS}")
    if run_id is None:
        run_id = new_run_id()
        while run_dir(task, run_id).exists():
            run_id = new_run_id()
    if not RUN_ID_RE.match(run_id):
        raise ValueError("run_id must look like 20261207T161234Z_4f2a9c1d")
    path = run_dir(task, run_id)
    if path.exists():
        raise FileExistsError(f"run {run_id} already exists at {path}")
    path.mkdir(parents=True)
    (path / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    (path / "run.log").write_text("")
    _write_json(path / "metadata.json", {
        "schema_version": 1,
        "run_id": run_id,
        "task": task,
        "model": model,
        "model_source": str(model_source) if model_source else None,
        "project_version": project_version(),
        "status": "running",
        "legacy": False,
        "created_utc": utc_now(),
        "started_utc": utc_now(),
        "finished_utc": None,
        "command": command,
        "artifacts": {},
    })
    return path


def _prediction_frame(rows: Iterable[dict[str, Any]]):
    import pandas as pd

    records = []
    for row in rows:
        item = dict(row)
        pred = item.get("pred")
        if isinstance(pred, (list, tuple)):
            for i, value in enumerate(pred, 1):
                item[f"pred_{i}"] = value
            item.pop("pred")
        records.append(item)
    return pd.DataFrame(records)


def write_predictions(run_path: Path, rows: Iterable[dict[str, Any]]) -> None:
    frame = _prediction_frame(rows)
    if frame.empty:
        raise RunValidationError("no predictions to write")
    frame.to_parquet(run_path / "predictions.parquet", index=False)


def write_fold_metrics(run_path: Path, rows: Iterable[dict[str, Any]]) -> None:
    import pandas as pd

    records = list(rows)
    if not records:
        return
    pd.DataFrame(records).to_csv(run_path / "fold_metrics.csv", index=False)


def copy_model_snapshot(model_source: Path, run_path: Path) -> dict[str, Any]:
    """Store the model directory used by the run, plus a checksum manifest."""
    model_source = Path(model_source)
    dest = run_path / "model"
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(
        model_source, dest,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache", ".git"),
    )
    files = {}
    for path in sorted(dest.rglob("*")):
        if path.is_file():
            files[str(path.relative_to(dest))] = {
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "bytes": path.stat().st_size,
            }
    manifest = {"source": str(model_source), "kind": "source_snapshot", "files": files}
    _write_json(dest / "manifest.json", manifest)
    return manifest


def summarize_metrics(task: str, metrics: dict[str, Any]) -> dict[str, Any]:
    """Small, comparable subset for the registry/latest files."""
    score = metrics.get("openplastic_score")
    if isinstance(score, (int, float)) and not math.isnan(float(score)):
        return {"openplastic_score": float(score)}
    endpoints = metrics.get("endpoints")
    if isinstance(endpoints, dict):
        out = {}
        for name, value in endpoints.items():
            if isinstance(value, dict):
                values = value.get("metrics") if isinstance(value.get("metrics"), dict) else value
                out[name] = {k: values[k] for k in ("mae", "rmse", "r2", "score")
                             if k in values}
        return {"endpoints": out}
    return {}


def _entry_from_metadata(path: Path) -> dict[str, Any]:
    meta = read_json(path / "metadata.json")
    try:
        stored_path = path.relative_to(ROOT)
    except ValueError:  # test/temporary run store outside the repository
        stored_path = path
    entry = {
        "run_id": meta["run_id"],
        "task": meta["task"],
        "model": meta.get("model"),
        "status": meta.get("status"),
        "legacy": bool(meta.get("legacy", False)),
        "path": str(stored_path),
        "created_utc": meta.get("created_utc"),
        "finished_utc": meta.get("finished_utc"),
        "dataset_version": meta.get("dataset_version"),
        "protocol_version": meta.get("protocol_version"),
        "results_version": meta.get("results_version"),
        "metrics": meta.get("metrics", {}),
    }
    if meta.get("source_result"):
        entry["source_result"] = meta["source_result"]
    return entry


def validate_run_artifacts(path: Path) -> dict[str, Any]:
    """Check a completed run before it is allowed into registry/latest."""
    path = Path(path)
    if not path.is_dir():
        raise RunValidationError(f"run directory does not exist: {path}")
    missing = [name for name in REQUIRED_ARTIFACTS if not (path / name).is_file()]
    if missing:
        raise RunValidationError(f"missing artifacts: {', '.join(missing)}")
    if not (path / "model").is_dir():
        raise RunValidationError("missing model/ artifact directory")

    meta = read_json(path / "metadata.json")
    if meta.get("status") != "completed":
        raise RunValidationError(f"run status is {meta.get('status')!r}, not completed")
    if path.name != meta.get("run_id"):
        raise RunValidationError("metadata run_id does not match the directory name")
    metrics = read_json(path / "metrics.json")
    if not isinstance(metrics, dict) or not metrics:
        raise RunValidationError("metrics.json must contain a non-empty object")
    try:
        import pandas as pd
        predictions = pd.read_parquet(path / "predictions.parquet")
    except Exception as exc:  # pragma: no cover - dependency/IO failure
        raise RunValidationError(f"predictions.parquet is unreadable: {exc}") from exc
    if predictions.empty:
        raise RunValidationError("predictions.parquet has no rows")
    if not (path / "run.log").read_text(errors="ignore").strip():
        raise RunValidationError("run.log is empty")
    return meta


def finalize_run(path: Path, *, result: dict[str, Any], metrics: dict[str, Any],
                 predictions: list[dict[str, Any]], fold_metrics: list[dict[str, Any]] = (),
                 model_source: Path | None = None,
                 dataset_version: str | None = None,
                 protocol_version: str | None = None,
                 results_version: str | None = None) -> dict[str, Any]:
    """Write all artifacts, validate, then make the run visible in registry/latest."""
    _write_json(path / "metrics.json", metrics)
    write_predictions(path, predictions)
    write_fold_metrics(path, fold_metrics)
    model_manifest = None
    if model_source is not None and Path(model_source).is_dir():
        model_manifest = copy_model_snapshot(Path(model_source), path)

    meta = read_json(path / "metadata.json")
    meta.update({
        "status": "completed",
        "finished_utc": utc_now(),
        "dataset_version": dataset_version,
        "protocol_version": protocol_version,
        "results_version": results_version,
        "metrics": summarize_metrics(meta["task"], metrics),
        "artifacts": {
            "config": "config.yaml",
            "metrics": "metrics.json",
            "predictions": "predictions.parquet",
            "fold_metrics": "fold_metrics.csv" if (path / "fold_metrics.csv").exists() else None,
            "log": "run.log",
            "model": "model",
            "model_manifest": "model/manifest.json" if model_manifest else None,
        },
        "summary": result.get("submission", {}) if isinstance(result, dict) else {},
    })
    _write_json(path / "metadata.json", meta)
    validate_run_artifacts(path)
    entry = _entry_from_metadata(path)
    upsert_registry_entry(entry)
    refresh_latest()
    return entry


def fail_run(path: Path, error: str) -> dict[str, Any]:
    """Record a failed run without touching the latest successful pointer."""
    meta = read_json(path / "metadata.json")
    meta.update({
        "status": "failed",
        "finished_utc": utc_now(),
        "error": error[-4000:],
        "metrics": {},
    })
    _write_json(path / "metadata.json", meta)
    entry = _entry_from_metadata(path)
    upsert_registry_entry(entry)
    refresh_latest()
    return entry


# --------------------------------------------------------------------- registry
def load_registry() -> dict[str, Any]:
    if REGISTRY_PATH.exists():
        return read_json(REGISTRY_PATH)
    return {"schema_version": 1, "updated_utc": utc_now(), "runs": []}


def save_registry(registry: dict[str, Any]) -> None:
    registry["updated_utc"] = utc_now()
    registry["project_version"] = project_version()
    _write_json(REGISTRY_PATH, registry)


def upsert_registry_entry(entry: dict[str, Any]) -> None:
    registry = load_registry()
    runs = [r for r in registry.get("runs", []) if r.get("run_id") != entry["run_id"]]
    runs.append(entry)
    runs.sort(key=lambda r: (r.get("created_utc") or "", r.get("run_id") or ""))
    registry["runs"] = runs
    save_registry(registry)


def _successful(entries: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    return [e for e in entries if e.get("status") == "completed"]


def select_latest(entries: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Most recent completed run per task. Failed runs never qualify."""
    latest: dict[str, dict[str, Any]] = {}
    for entry in _successful(entries):
        task = entry.get("task")
        if task not in TASKS:
            continue
        old = latest.get(task)
        key = (entry.get("finished_utc") or entry.get("created_utc") or "",
               entry.get("run_id") or "")
        if old is None or key > (old.get("finished_utc") or old.get("created_utc") or "",
                                 old.get("run_id") or ""):
            latest[task] = entry
    return latest


def compatible_key(entry: dict[str, Any]) -> str:
    return "|".join(str(entry.get(k) or "unknown")
                    for k in ("task", "dataset_version", "protocol_version"))


def select_best(entries: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Best score per compatible task/dataset/protocol; never mixes protocols."""
    best: dict[str, dict[str, Any]] = {}
    for entry in _successful(entries):
        score = entry.get("metrics", {}).get("openplastic_score")
        if not isinstance(score, (int, float)) or math.isnan(float(score)):
            continue
        key = compatible_key(entry)
        old = best.get(key)
        if old is None or float(score) > float(old["metrics"]["openplastic_score"]):
            best[key] = entry
    return best


def refresh_latest(registry: dict[str, Any] | None = None) -> dict[str, Any]:
    registry = registry or load_registry()
    entries = registry.get("runs", [])
    legacy = [e for e in entries
              if e.get("status") == "completed" and e.get("legacy", False)]
    legacy_latest: dict[str, dict[str, Any]] = {}
    for entry in legacy:
        task = entry.get("task")
        old = legacy_latest.get(task)
        key = (entry.get("finished_utc") or entry.get("created_utc") or "",
               entry.get("run_id") or "")
        if old is None or key > (old.get("finished_utc") or old.get("created_utc") or "",
                                 old.get("run_id") or ""):
            legacy_latest[task] = entry
    tracked = [e for e in _successful(entries) if not e.get("legacy", False)]
    payload = {
        "schema_version": 1,
        "generated_utc": utc_now(),
        "project_version": project_version(),
        "latest": select_latest(entries),
        "best": select_best(entries),
        "legacy_latest": legacy_latest,
        "counts": {
            "tracked_completed": len(tracked),
            "legacy_completed": len(legacy),
            "failed": sum(1 for e in entries if e.get("status") == "failed"),
        },
    }
    _write_json(LATEST_PATH, payload)
    return payload
