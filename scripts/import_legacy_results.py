"""Import published result JSONs as read-only legacy runs.

The published files under ``results/`` remain the canonical historical artifacts and
are never modified. This script writes small metadata records under ``runs/legacy/``
and adds them to ``runs/registry.json``. Legacy entries are excluded from the tracked
``latest``/``best`` pointers in ``runs/latest.json``.

    .venv/bin/python scripts/import_legacy_results.py
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.tracking import (LEGACY_DIR, ROOT as TRACKING_ROOT, _entry_from_metadata,
                          _write_json, refresh_latest, summarize_metrics,
                          upsert_registry_entry, utc_now)


def _iso_utc(value: str | None, fallback: datetime) -> str:
    if value:
        try:
            return (datetime.fromisoformat(value.replace("Z", "+00:00"))
                    .astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
        except ValueError:
            pass
    return fallback.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _json_safe(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _result_files() -> list[tuple[str, Path, str]]:
    found: list[tuple[str, Path, str]] = []
    for path in sorted((ROOT / "results").glob("*/models/*.json")):
        found.append(("temperature", path, path.parent.parent.name))
    for path in sorted((ROOT / "results" / "ph").glob("*/models/*.json")):
        found.append(("ph", path, path.parent.parent.name))
    for path in sorted((ROOT / "results" / "biodegradation").glob("*/models/*.json")):
        found.append(("degradation", path, path.parent.parent.name))
    return found


def _metrics(task: str, result: dict[str, Any]) -> dict[str, Any]:
    if task == "degradation":
        endpoints = {}
        for name, endpoint in (result.get("endpoints") or {}).items():
            endpoints[name] = {
                "metrics": endpoint.get("metrics", {}),
                "n_records": endpoint.get("n_records"),
                "n_papers": endpoint.get("n_papers"),
            }
        return {"endpoints": endpoints}
    return result.get("metrics", {})


def _predictions_available(task: str, result: dict[str, Any]) -> bool:
    if task == "degradation":
        return any((endpoint.get("predictions") or [])
                   for endpoint in (result.get("endpoints") or {}).values())
    return bool(result.get("predictions"))


def import_one(task: str, path: Path, results_version: str) -> dict[str, Any]:
    result = json.loads(path.read_text())
    evaluation = result.get("evaluation", {})
    submission = result.get("submission", {})
    model = submission.get("directory") or path.stem
    stamp = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
    finished = _iso_utc(evaluation.get("evaluated_utc"), stamp)
    timestamp_source = ("evaluation.evaluated_utc"
                        if evaluation.get("evaluated_utc") else "source_file_mtime")
    run_id = f"legacy-{task}-{results_version}-{model}"
    legacy_dir = LEGACY_DIR / task / results_version / model
    source = path.relative_to(TRACKING_ROOT).as_posix()
    metrics = _json_safe(_metrics(task, result))

    metadata = {
        "schema_version": 1,
        "run_id": run_id,
        "task": task,
        "model": model,
        "submission_name": submission.get("name"),
        "status": evaluation.get("status", "completed"),
        "legacy": True,
        "created_utc": finished,
        "finished_utc": finished,
        "timestamp_source": timestamp_source,
        "source_result": source,
        "results_version": results_version,
        "dataset_version": evaluation.get("dataset_version"),
        "protocol_version": evaluation.get("protocol_version"),
        "metrics": metrics,
        "metrics_summary": summarize_metrics(task, metrics),
        "evaluation": {k: evaluation.get(k) for k in (
            "split", "n_repeats", "n_folds", "evaluations_run", "evaluated_utc",
            "dataset_sha256", "splits_sha256", "model_sha256", "input_schema_sha256",
            "evaluator_commit") if k in evaluation},
        "config": {
            "available": False,
            "reason": "Historical evaluation predates unified run configuration storage.",
        },
        "predictions": {
            "available": _predictions_available(task, result),
            "storage": "embedded_in_source_result",
            "path": source,
        },
        "model_artifact": {
            "available": False,
            "reason": "Historical submissions contain model code, not a serialized trained artifact.",
            "source_code": f"src/models/{model}",
        },
        "source_result_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "source_result_bytes": path.stat().st_size,
        "note": "Imported from published results; not a v0.0.1 tracked run.",
    }
    _write_json(legacy_dir / "metadata.json", metadata)
    entry = _entry_from_metadata(legacy_dir)
    entry["metrics"] = metadata["metrics_summary"]
    upsert_registry_entry(entry)
    return entry


def main() -> int:
    LEGACY_DIR.mkdir(parents=True, exist_ok=True)
    entries = []
    for task, path, version in _result_files():
        entries.append(import_one(task, path, version))

    counts = Counter(entry["task"] for entry in entries)
    versions = Counter(f"{entry['task']}:{entry.get('results_version')}"
                       for entry in entries)
    _write_json(LEGACY_DIR / "index.json", {
        "schema_version": 1,
        "generated_utc": utc_now(),
        "note": "Read-only metadata imported from results/. Source results are unchanged.",
        "counts": dict(sorted(counts.items())),
        "versions": dict(sorted(versions.items())),
        "runs": entries,
    })
    latest = refresh_latest()
    print(f"imported {len(entries)} legacy runs: {dict(counts)}")
    print(f"registry: runs/registry.json; latest: runs/latest.json "
          f"(tracked={latest['counts']['tracked_completed']}, "
          f"legacy={latest['counts']['legacy_completed']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
