"""Task bindings for the OpenPlastic optimal-pH benchmark.

The temperature benchmark's machinery is task-agnostic and is reused unchanged:
`benchmark.metrics` (all metric math), `benchmark.splits` (fold assignment, leakage
checks, partitioning), and `benchmark.dataset` (Record/Dataset containers, JSONL
reading). The score blend is pH-specific (the generic
`benchmark.scoring.openplastic_score` is unchanged and still serves the temperature
task).

This module supplies only what IS task-specific:

  - the pH config (configs/ph_config.yaml; the temperature config is untouched),
  - dataset/split paths under `dataset/ph/<version>` and `splits/ph/<version>`,
  - the outcome fields stripped from prediction samples (best_ph and friends),
  - the ph_v0.5 measured-activity score: per-record curves, retention, and the
    paper-balanced mean that is the OpenPlastic pH Score,
  - pH-error diagnostics (MAE/RMSE/correlations) for reporting alongside the score,
  - prediction validation for the single unrounded pH value (mirrors
    benchmark.validation's strictness, minus the grid the ph_v0.5 protocol removed).

`ph_openplastic_score` is kept ONLY so scripts/verify_ph_results.py can re-verify the
frozen ph_v0.4 archive (results/ph/v0.3.0) against the blend that produced it; the
active protocol scores with `ph_activity_score`. Nothing here imports the temperature
config, and no temperature file is modified.
"""
from __future__ import annotations

import hashlib
import json
import math
import numbers
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from benchmark import metrics as M
from benchmark import ph_soft_metrics as SM
from benchmark.dataset import Dataset, Record, read_jsonl
from benchmark.validation import ValidationError

ROOT = Path(__file__).resolve().parents[2]

# Fields a model must never see at prediction time: the answer, anything derived from
# it, and the bookkeeping that would identify it. pH analogues of
# benchmark.dataset.OUTCOME_FIELDS. `tested_ph_values` is stripped because on PAZY
# rows it IS the swept range whose argmax produced the answer.
PH_OUTCOME_FIELDS = frozenset({
    "best_ph", "tested_ph_values", "label_source", "optimum_type", "near_tie",
    "preferred", "comparison_weight",
})

PH_CONFIG_PATH = ROOT / "configs" / "ph_config.yaml"
PH_FEATURE_SCHEMA_PATH = ROOT / "configs" / "ph_feature_schema.json"


@lru_cache(maxsize=1)
def load_ph_feature_schema() -> dict[str, Any]:
    """Current model-facing schema; stored dataset schemas remain archival."""
    return json.loads(PH_FEATURE_SCHEMA_PATH.read_text())


def ph_input_schema_identity() -> dict[str, str]:
    return {"version": load_ph_feature_schema()["schema_version"],
            "path": "configs/ph_feature_schema.json",
            "sha256": hashlib.sha256(PH_FEATURE_SCHEMA_PATH.read_bytes()).hexdigest()}


def model_input_view(raw: dict[str, Any], training: bool = False) -> dict[str, Any]:
    """Allow only declared fields, never raw buffer payloads or derived encodings.

    Training keeps labels, comparison candidates and paper grouping identifiers.
    Provenance stays evaluator-side so measured curves and raw conditions cannot
    be smuggled into features. Source records are never modified.
    """
    schema = load_ph_feature_schema()
    fields = list(schema["input_record_fields"])
    if training:
        fields += schema["training_record_fields"]
    out = {k: raw[k] for k in fields if k in raw}
    feats = raw.get("features") or {}
    out["features"] = {
        k: v for k, v in feats.items() if k in schema["input_features"]
        and (v is None or isinstance(v, (str, int, float, bool)))
    }
    return out


def training_view(records: list[Record]) -> list[dict[str, Any]]:
    """pH-specific training boundary, shared by optimal and pairwise records."""
    return [model_input_view(r.raw, training=True) for r in records]


def load_ph_config(path: Path | None = None) -> dict[str, Any]:
    import yaml
    return yaml.safe_load((path or PH_CONFIG_PATH).read_text())


def load_ph_dataset(version: str | None = None, root: Path | None = None) -> Dataset:
    """Load `dataset/ph/<version>`, the pH task's own namespace."""
    if version is None:
        version = load_ph_config()[  # pragma: no cover - convenience default
            "dataset_version"]
    base = (root or ROOT) / "data" / "dataset" / "ph" / version
    if not base.exists():
        raise FileNotFoundError(f"no pH dataset version at {base}")
    opt = [Record(r) for r in read_jsonl(base / "optimal_ph.jsonl")]
    prs = [Record(r) for r in read_jsonl(base / "ph_pairs.jsonl")]
    schema = load_ph_feature_schema()
    meta = json.loads((base / "metadata.json").read_text())
    return Dataset(version=version, optimal=opt, pairs=prs, schema=schema, metadata=meta)


def load_ph_splits(version: str, name: str = "cross_paper",
                   root: Path | None = None) -> dict[str, Any]:
    path = (root or ROOT) / "data" / "splits" / "ph" / version / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(f"no pH split file at {path}; run scripts/make_ph_splits.py")
    return json.loads(path.read_text())


def to_prediction_sample(record: Record, keep_sequence: bool = True) -> dict[str, Any]:
    """The view of a pH record a model is allowed to see.

    Same contract as benchmark.dataset.to_prediction_sample: drops the target, anything
    derived from it, and source identifiers; keeps `enzyme_id` (join key for the
    published embedding table) and the sequence unless `keep_sequence` is False.

    `provenance` is dropped wholesale, not just curve-masked: under ph_v0.5 the score
    is computed from each record's own measured activity-vs-pH curve, and the
    B_plasticdb_series provenance ships exactly that curve (experiment_ph_values /
    experiment_mean_values). A model that could read it would name the measured peak
    and score a guaranteed 100. Every legitimate pre-experiment signal lives in
    `features` (governed by configs/ph_feature_schema.json) or the top-level
    enzyme/polymer/organism fields; `assay_temperature_c` is already a schema feature.
    """
    out = model_input_view(record.raw)
    if not keep_sequence:
        out.pop("enzyme_sequence", None)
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
    """pH-error diagnostics for one pooled set of out-of-fold predictions.

    Reported alongside the activity score but NEVER scored under ph_v0.5: MAE, RMSE,
    Balanced MAE (equal-weight mean of per-group MAEs over cfg.macro_groups), R^2,
    Pearson and Spearman. `paper_ids` is accepted for signature parity and for future
    paper-level reporting; no diagnostic needs it.

    Empty groups never enter Balanced MAE (they carry no information and are not
    scored as failures), but they are reported explicitly in
    balanced_mae_per_group / balanced_mae_empty_groups so nothing is silently
    omitted.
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


def ph_openplastic_score(metrics: dict[str, Any], weights: dict[str, float],
                         scale: float = 100.0) -> float:
    """The LEGACY ph_v0.3/ph_v0.4 soft-accuracy blend - kept only to re-verify the
    frozen ph_v0.4 archive (results/ph/v0.3.0). The active protocol scores with
    `ph_activity_score`.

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
    averaged), from the PAZY provenance artifact. These are the SAME measured points
    the PAZY sweep optima were derived from; nothing is interpolated and no activity
    is evaluated at unmeasured pH. Returns {} when the artifact is absent."""
    path = (root or ROOT) / "data" / "dataset" / "pazy_openplastic_candidate" / "ph_series_labels.json"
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


def build_ph_curves(data: Dataset) -> dict[str, tuple[list[float], list[float]]]:
    """The measured activity-vs-pH curve of every SCOREABLE record, keyed by record id.

    A record is scoreable when its own experiment has a measured curve with >= 2
    points: B_plasticdb_series rows ship their replicate-averaged series in-row
    (provenance.experiment_ph_values / experiment_mean_values), C_pazy_series rows
    join the PAZY provenance artifact by experiment_id. A_reported rows have no
    measured series anywhere and are absent from the result - the evaluator scores
    only what was actually measured. Records whose curve cannot support scoring
    (non-positive peak) are also absent; `compute_ph_activity_metrics` counts them.
    """
    pazy = load_ph_curves()
    curves: dict[str, tuple[list[float], list[float]]] = {}
    for rec in data.optimal:
        src = rec.get("label_source")
        if src == "B_plasticdb_series":
            pv = rec.get("provenance") or {}
            phs, vals = pv.get("experiment_ph_values"), pv.get("experiment_mean_values")
            if phs and vals and len(phs) == len(vals) and len(phs) >= 2:
                curves[rec.id] = ([float(p) for p in phs], [float(v) for v in vals])
        elif src == "C_pazy_series":
            curve = pazy.get(rec.get("experiment_id"))
            if curve is not None:
                curves[rec.id] = curve
    return curves


def compute_ph_activity_metrics(rows: Sequence[dict[str, Any]],
                                curves: dict[str, tuple[list[float], list[float]]],
                                ) -> dict[str, Any]:
    """The ph_v0.5 scoring metrics for one pooled set of out-of-fold predictions.

    For every record with a measured curve, the prediction is snapped to the nearest
    MEASURED pH of that record's own curve (ties to the lower pH, never interpolated)
    and retention = activity at the snapped pH / peak measured activity is computed
    (`ph_soft_metrics.activity_retention`). Aggregation is paper-balanced: the score
    metric is the mean over papers of the per-paper mean retention, so the three
    papers holding 87% of the scoreable records cannot dominate. Records without a
    curve (A_reported) and curves that cannot support scoring are excluded from the
    score and counted; nothing is silently dropped.
    """
    per_paper: dict[str, list[float]] = {}
    per_source: dict[str, list[float]] = {}
    micro: list[float] = []
    n_unscored = 0
    n_unusable = 0
    for r in rows:
        curve = curves.get(r["id"])
        if curve is None:
            n_unscored += 1
            continue
        res = SM.activity_retention(float(r["pred"]), curve[0], curve[1])
        if res is None:
            n_unusable += 1
            continue
        per_paper.setdefault(r["paper_id"], []).append(res["retention"])
        if r.get("label_source") is not None:
            per_source.setdefault(r["label_source"], []).append(res["retention"])
        micro.append(res["retention"])
    out: dict[str, Any] = {
        "n_scored": len(micro),
        "n_unscored": n_unscored,
        "n_curves_unusable": n_unusable,
        "micro_retention": (float(np.mean(micro)) if micro else float("nan")),
    }
    if per_paper:
        paper_means = [float(np.mean(v)) for v in per_paper.values()]
        out["macro_retention"] = float(np.mean(paper_means))
        # Spread across papers: how much the score depends on which papers exist.
        out["macro_retention_sd_papers"] = float(np.std(paper_means, ddof=0))
    else:
        out["macro_retention"] = float("nan")
        out["macro_retention_sd_papers"] = float("nan")
    out["retention_per_paper"] = {
        p: {"n": len(v), "retention": float(np.mean(v))}
        for p, v in sorted(per_paper.items())
    }
    # Where the score comes from: B_plasticdb_series vs C_pazy_series (A_reported
    # rows have no curve and never appear). Absent when rows carry no label_source.
    if per_source:
        out["retention_per_label_source"] = {
            s: {"n": len(v), "retention": float(np.mean(v))}
            for s, v in sorted(per_source.items())
        }
    return out


def ph_activity_score(metrics: dict[str, Any], scale: float = 100.0) -> float:
    """The ph_v0.5 OpenPlastic pH Score: `scale` x macro (paper-balanced) retention.

    Retention is a fraction in [0, 1] (the snapped pH can at best hit the measured
    peak, at worst the weakest measured point). A missing or NaN macro retention
    makes the score undefined rather than silently substituting; a value outside
    [0, 1] is a bug and is rejected.
    """
    v = metrics.get("macro_retention")
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return float("nan")
    v = float(v)
    if not 0.0 <= v <= 1.0 + 1e-9:
        raise ValueError(f"macro_retention = {v} is not a fraction in [0, 1]")
    return round(float(scale) * min(v, 1.0), 4)
