"""Task bindings for the OpenPlastic optimal-pH benchmark.

The temperature benchmark's machinery is task-agnostic and is reused unchanged:
`benchmark.metrics` (all metric math), `benchmark.splits` (fold assignment, leakage
checks, partitioning), `benchmark.scoring.openplastic_score` (the weighted blend),
and `benchmark.dataset` (Record/Dataset containers, JSONL reading).

This module supplies only what IS task-specific:

  - the pH config (benchmark/ph_config.yaml; the temperature config is untouched),
  - dataset/split paths under `dataset/ph/<version>` and `splits/ph/<version>`,
  - the outcome fields stripped from prediction samples (best_ph and friends),
  - metric computation with pH wording (the secondary-tolerance key is named after
    the configured tolerance instead of the temperature task's acc_within_10c_*),
  - prediction validation with pH wording (mirrors benchmark.validation).

Nothing here imports the temperature config, and no temperature file is modified.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from benchmark import metrics as M
from benchmark.dataset import IDENTIFIER_FIELDS, Dataset, Record, read_jsonl
from benchmark.validation import ValidationError

ROOT = Path(__file__).resolve().parents[1]

# Fields a model must never see at prediction time: the answer, anything derived from
# it, and the bookkeeping that would identify it. pH analogues of
# benchmark.dataset.OUTCOME_FIELDS. `tested_ph_values` is stripped because on PAZY
# rows it IS the swept range whose argmax produced the answer.
PH_OUTCOME_FIELDS = frozenset({
    "best_ph", "tested_ph_values", "label_source", "optimum_type", "near_tie",
    "preferred", "comparison_weight",
})

PH_CONFIG_PATH = ROOT / "benchmark" / "ph_config.yaml"


def load_ph_config(path: Path | None = None) -> dict[str, Any]:
    import yaml
    return yaml.safe_load((path or PH_CONFIG_PATH).read_text())


def load_ph_dataset(version: str | None = None, root: Path | None = None) -> Dataset:
    """Load `dataset/ph/<version>`, the pH task's own namespace."""
    if version is None:
        version = load_ph_config()[  # pragma: no cover - convenience default
            "dataset_version"]
    base = (root or ROOT) / "dataset" / "ph" / version
    if not base.exists():
        raise FileNotFoundError(f"no pH dataset version at {base}")
    opt = [Record(r) for r in read_jsonl(base / "optimal_ph.jsonl")]
    prs = [Record(r) for r in read_jsonl(base / "ph_pairs.jsonl")]
    schema = json.loads((base / "feature_schema.json").read_text())
    meta = json.loads((base / "metadata.json").read_text())
    return Dataset(version=version, optimal=opt, pairs=prs, schema=schema, metadata=meta)


def load_ph_splits(version: str, name: str = "cross_paper",
                   root: Path | None = None) -> dict[str, Any]:
    path = (root or ROOT) / "splits" / "ph" / version / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(f"no pH split file at {path}; run tools/make_ph_splits.py")
    return json.loads(path.read_text())


def to_prediction_sample(record: Record, keep_sequence: bool = True) -> dict[str, Any]:
    """The view of a pH record a model is allowed to see.

    Same contract as benchmark.dataset.to_prediction_sample: drops the target, anything
    derived from it, and source identifiers; keeps `enzyme_id` (join key for the
    published embedding table) and the sequence unless `keep_sequence` is False.
    """
    out = {k: v for k, v in record.raw.items()
           if k not in PH_OUTCOME_FIELDS and k not in IDENTIFIER_FIELDS}
    if not keep_sequence:
        out.pop("enzyme_sequence", None)
    out["features"] = dict(record.features)
    return out


def validate_ph_prediction(pred: Any, grid: Sequence[float], n: int,
                           ph_min: float, ph_max: float, require_distinct: bool,
                           where: str = "") -> list[float]:
    """Check one model output against the pH task's rules and return plain floats.

    Mirrors benchmark.validation.validate_prediction rule for rule; the wording says pH
    so submission authors are not told their pH values are temperatures.
    """
    tag = f" ({where})" if where else ""
    if isinstance(pred, (str, bytes)) or not isinstance(pred, Sequence):
        raise ValidationError(f"prediction must be a sequence of {n} pH values{tag}, "
                              f"got {type(pred).__name__}")
    if len(pred) != n:
        raise ValidationError(f"expected exactly {n} pH values, got {len(pred)}{tag}")
    out: list[float] = []
    for v in pred:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValidationError(f"pH value {v!r} is not a number{tag}")
        v = float(v)
        if v != v or v in (float("inf"), float("-inf")):
            raise ValidationError(f"pH value {v} is not finite{tag}")
        if not ph_min <= v <= ph_max:
            raise ValidationError(f"pH value {v} outside [{ph_min}, {ph_max}]{tag}")
        if grid and v not in set(float(g) for g in grid):
            raise ValidationError(f"pH value {v} is not on the configured grid{tag}")
        out.append(v)
    if require_distinct and len(set(out)) != n:
        raise ValidationError(f"the {n} pH values must be distinct, got {out}{tag}")
    return out


def _secondary_key(cfg: dict[str, Any]) -> str:
    tol = float(cfg["evaluation"]["secondary_tolerance_ph"])
    return f"acc_within_{tol:g}ph"


def compute_ph_metrics(y_true, preds, cfg: dict[str, Any]) -> dict[str, Any]:
    """All leaderboard metrics for one pooled set of out-of-fold pH predictions.

    Runs the shared benchmark.metrics.compute_all and renames the secondary-tolerance
    keys to the pH task's naming (acc_within_1ph_* for the shipped 1.0 tolerance),
    so leaderboard listings never inherit the temperature task's acc_within_10c_* name.
    """
    ev = cfg["evaluation"]
    m = M.compute_all(y_true, preds, ev["tolerance_ph"], ev["secondary_tolerance_ph"],
                      cfg["macro_groups"])
    key = _secondary_key(cfg)
    for suffix in ("top1", "top3"):
        old = f"acc_within_10c_{suffix}"
        if old in m:
            m[f"{key}_{suffix}"] = m.pop(old)
    return m
