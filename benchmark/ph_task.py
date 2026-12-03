"""Task bindings for the OpenPlastic optimal-pH benchmark.

The temperature benchmark's machinery is task-agnostic and is reused unchanged:
`benchmark.metrics` (all metric math), `benchmark.splits` (fold assignment, leakage
checks, partitioning), and `benchmark.dataset` (Record/Dataset containers, JSONL
reading). The score blend is pH-specific (the generic
`benchmark.scoring.openplastic_score` is unchanged and still serves the temperature
task).

This module supplies only what IS task-specific:

  - the pH config (benchmark/ph_config.yaml; the temperature config is untouched),
  - dataset/split paths under `dataset/ph/<version>` and `splits/ph/<version>`,
  - the outcome fields stripped from prediction samples (best_ph and friends),
  - the ph_v0.5 continuous-regression metrics and score,
  - prediction validation for the single unrounded pH value (mirrors
    benchmark.validation's strictness, minus the grid the ph_v0.5 protocol removed).

`ph_openplastic_score` is kept ONLY so tools/verify_ph_results.py can re-verify the
frozen ph_v0.4 archive (results/ph/v0.3.0) against the blend that produced it; the
active protocol scores with `ph_regression_score`. Nothing here imports the
temperature config, and no temperature file is modified.
"""
from __future__ import annotations

import json
import math
import numbers
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from benchmark import metrics as M
from benchmark import ph_soft_metrics as SM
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


def validate_ph_continuous_prediction(pred: Any, ph_min: float, ph_max: float,
                                      where: str = "") -> float:
    """Check one model output under the ph_v0.5 contract and return a plain float.

    The prediction must be ONE continuous pH value: a single real number, finite,
    inside the physical pH scale [ph_min, ph_max]. There is no grid, no rounding and
    no distinctness rule - the value is evaluated exactly as returned, so returning
    grid-snapped or rounded values only costs the model accuracy.
    """
    tag = f" ({where})" if where else ""
    if isinstance(pred, (str, bytes, bool)) or isinstance(pred, (Sequence, np.ndarray)):
        raise ValidationError(
            f"prediction must be one continuous pH number{tag}, got "
            f"{type(pred).__name__}: {pred!r}")
    if not isinstance(pred, numbers.Real):
        raise ValidationError(
            f"prediction must be one continuous pH number{tag}, got "
            f"{type(pred).__name__}: {pred!r}")
    v = float(pred)
    if not math.isfinite(v):
        raise ValidationError(f"pH prediction {v} is not finite{tag}")
    if not ph_min <= v <= ph_max:
        raise ValidationError(
            f"pH prediction {v} outside the physical pH scale "
            f"[{ph_min}, {ph_max}]{tag}")
    return v


def compute_ph_regression_metrics(y_true, preds, cfg: dict[str, Any],
                                  paper_ids: Sequence[Any] | None = None
                                  ) -> dict[str, Any]:
    """The ph_v0.5 leaderboard metrics for one pooled set of out-of-fold predictions.

    Continuous regression only: MAE, RMSE, Balanced MAE (equal-weight mean of
    per-group MAEs over cfg.macro_groups), R^2, Pearson and Spearman. Top-K, soft
    accuracy and fixed tolerances are gone from the protocol. `paper_ids` is accepted
    for signature parity with the ph_v0.4 metric computer and for future
    paper-level reporting; no ph_v0.5 metric needs it.

    Empty groups never enter Balanced MAE (they carry no information and are not
    scored as failures), but they are reported explicitly in
    balanced_mae_per_group / balanced_mae_empty_groups so nothing is silently
    omitted. With the shipped folds, each pooled repeat covers every label exactly
    once, so no group is ever empty in an official run.
    """
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(preds, dtype=float)
    groups = cfg["macro_groups"]
    out: dict[str, Any] = {
        "mae": M.mae(y, p),
        "rmse": M.rmse(y, p),
        "r2": M.r_squared(y, p),
        "pearson": M.pearson(y, p),
        "spearman": M.spearman(y, p),
        "n_samples": int(len(y)),
    }
    bm, per_group = M.balanced_mae(y, p, groups)
    out["balanced_mae"] = bm
    out["balanced_mae_per_group"] = per_group
    out["balanced_mae_empty_groups"] = [k for k, d in per_group.items()
                                        if d["mae"] is None]
    return out


def ph_regression_score(metrics: dict[str, Any], weights: dict[str, float],
                        scale: float = 100.0, tau: float = 1.0) -> float:
    """The ph_v0.5 OpenPlastic pH Score.

        Score = scale * sum_k w_k * exp(-metric_k / tau)

    with metrics MAE, RMSE and Balanced MAE in pH units. Every exponential lies in
    (0, 1] for non-negative errors and the weights sum to 1, so the score is bounded
    in (0, scale]: exactly `scale` only when every error is 0, monotonically worse
    in each metric, approaching 0 as errors grow. A missing or NaN metric makes the
    score undefined (NaN) rather than silently dropping the term; negative errors
    are impossible and rejected.
    """
    total = 0.0
    for key, w in weights.items():
        v = metrics.get(key)
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return float("nan")
        v = float(v)
        if v < 0:
            raise ValueError(f"{key} = {v} is negative; errors cannot be")
        total += float(w) * math.exp(-v / float(tau))
    return round(float(scale) * total, 4)


def ph_openplastic_score(metrics: dict[str, Any], weights: dict[str, float],
                         scale: float = 100.0) -> float:
    """The LEGACY ph_v0.3/ph_v0.4 soft-accuracy blend - kept only to re-verify the
    frozen ph_v0.4 archive (results/ph/v0.3.0). The active protocol scores with
    `ph_regression_score`.

    Same contract as benchmark.scoring.openplastic_score (drop-in for the verifier),
    with one pH-specific rule: a model whose recommendations resolve no held-out
    comparison has no pairwise evidence at all - that term is dropped and the rest
    renormalise, instead of making the whole score undefined.
    """
    weights = dict(weights)
    pw_key = "pairwise_accuracy_exp_balanced"
    pw = metrics.get(pw_key)
    if pw is None or (isinstance(pw, float) and math.isnan(pw)):
        weights.pop(pw_key, None)
    total_w = sum(weights.values())
    if total_w <= 0:
        return float("nan")
    total = 0.0
    for key, w in weights.items():
        v = metrics.get(key)
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return float("nan")
        if not 0.0 <= float(v) <= 1.0:
            raise ValueError(f"{key} = {v} is not an accuracy in [0, 1]")
        total += w * float(v)
    return round(float(scale) * total / total_w, 4)


def load_ph_curves(root: Path | None = None) -> dict[str, tuple[list[float], list[float]]]:
    """Measured activity-vs-pH curves per experiment_id (primary readout, replicate-
    averaged). These are the SAME measured points the PAZY sweep optima were derived
    from, stored in the extraction provenance; nothing is interpolated and no activity
    is evaluated at unmeasured pH. Returns {} when the provenance artifact is absent
    (retention is then simply not reported)."""
    path = (root or ROOT) / "dataset" / "pazy_openplastic_candidate" / "ph_series_labels.json"
    if not path.exists():
        return {}
    series = json.loads(path.read_text())
    curves: dict[str, tuple[list[float], list[float]]] = {}
    for o in series.get("series_optima", []):
        pv = o.get("provenance") or {}
        phs, vals = pv.get("experiment_ph_values"), pv.get("experiment_mean_values")
        if phs and vals and len(phs) == len(vals) and len(phs) >= 2:
            curves[o["experiment_id"]] = ([float(p) for p in phs],
                                          [float(v) for v in vals])
    return curves


def compute_ph_retention(rows: Sequence[dict[str, Any]],
                         exp_of: dict[str, str | None],
                         curves: dict[str, tuple[list[float], list[float]]],
                         ) -> dict[str, Any]:
    """Diagnostic that needs dataset context beyond (label, prediction) arrays:
    activity retention / normalized regret of the single continuous prediction on
    measured activity-vs-pH curves, snapped to the nearest MEASURED pH (no
    interpolation, nothing fabricated). Reported but not scored under ph_v0.5."""
    out: dict[str, Any] = {}
    if not curves:
        return out
    rets = []
    for r in rows:
        curve = curves.get(exp_of.get(r["id"]))
        if not curve:
            continue
        res = SM.activity_retention(float(r["pred"]), curve[0], curve[1])
        if res:
            rets.append(res)
    if rets:
        out["activity_retention"] = sum(x["retention"] for x in rets) / len(rets)
        out["activity_regret_normalized"] = sum(
            1.0 - x["retention"] for x in rets) / len(rets)
        out["retention_n_curves"] = float(len(rets))
    return out
