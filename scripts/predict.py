"""Run a saved baseline on new records.

    .venv/bin/python scripts/predict.py \
        --run runs/temperature/20261207T161234Z_4f2a9c1d \
        --input samples.jsonl --out predictions.jsonl

The run directory must be a completed tracked run with ``model/final_model.json.gz``.
Input records are read as JSONL (one object per line) or as a JSON array/object. Only
``enzyme_id``, ``enzyme_sequence``, ``polymer`` and ``polymer_class`` are used; any
label, provenance or assay-outcome fields are ignored, so a record can be scored
before the experiment exists.

Degradation keeps endpoints separate: without ``--endpoint`` every endpoint is
predicted and returned as an object; with ``--endpoint`` one scalar is returned.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import baseline_models as B  # noqa: E402


def read_records(path: Path) -> list[dict[str, Any]]:
    text = path.read_text()
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    payload = json.loads(text)
    if isinstance(payload, dict):
        return [payload]
    if isinstance(payload, list):
        return payload
    raise ValueError("input must be a JSON object, a JSON array or JSONL")


def load_run(run_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    meta_path = run_path / "metadata.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"not a run directory: {run_path}")
    meta = json.loads(meta_path.read_text())
    if meta.get("status") != "completed":
        raise ValueError(f"run status is {meta.get('status')!r}, expected 'completed'")
    model_path = run_path / "model" / "final_model.json.gz"
    if not model_path.is_file():
        raise FileNotFoundError(
            f"{model_path} is missing; rerun scripts/run.py to regenerate the run")
    return meta, B.load_model(model_path)


def predict_one(task: str, model: dict[str, Any], record: dict[str, Any],
                endpoint: str | None = None) -> Any:
    sample = B.sample_view(record)
    if task == "temperature":
        pred = B.predict_temperature(model, sample)
        grid = set(model["grid"])
        if len(pred) != 3 or len(set(pred)) != 3 or any(p not in grid for p in pred):
            raise ValueError(f"invalid temperature prediction {pred}")
        return [float(p) for p in pred]
    if task == "ph":
        pred = B.predict_ph(model, sample)
        if not 0.0 <= pred <= 14.0:
            raise ValueError(f"invalid pH prediction {pred}")
        return pred
    if task == "degradation":
        return B.predict_degradation(model, sample, endpoint)
    raise ValueError(f"unknown task {task!r}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path,
                        help="completed run directory, e.g. runs/ph/<run_id>")
    parser.add_argument("--input", required=True, type=Path,
                        help="JSONL / JSON records to predict")
    parser.add_argument("--out", type=Path, default=None,
                        help="output JSONL (default: stdout)")
    parser.add_argument("--endpoint", default=None, choices=B.DEGRADATION_ENDPOINTS,
                        help="degradation only: one endpoint instead of all three")
    args = parser.parse_args()

    run_path = args.run.resolve()
    meta, model = load_run(run_path)
    task = meta["task"]
    if args.endpoint and task != "degradation":
        parser.error("--endpoint is only valid for the degradation task")

    records = read_records(args.input)
    lines = []
    for index, record in enumerate(records):
        pred = predict_one(task, model, record, args.endpoint)
        lines.append(json.dumps({
            "record_id": record.get("id", f"input_{index}"),
            "paper_id": record.get("paper_id"),
            "task": task,
            "endpoint": args.endpoint if task == "degradation" else None,
            "pred": pred,
        }))
    text = "\n".join(lines) + ("\n" if lines else "")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
        print(f"wrote {len(lines)} predictions to {args.out}", file=sys.stderr)
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
