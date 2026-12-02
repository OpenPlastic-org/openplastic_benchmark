"""Task bindings for the OpenPlastic optimal-pH benchmark.

The temperature benchmark's machinery is task-agnostic and is reused unchanged:
`benchmark.metrics` (all metric math), `benchmark.splits` (fold assignment, leakage
checks, partitioning), and `benchmark.dataset` (Record/Dataset containers, JSONL
reading). The score blend is pH-specific since ph_v0.3 (`ph_openplastic_score` below;
the generic `benchmark.scoring.openplastic_score` is unchanged and still serves the
temperature task).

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
import math
from pathlib import Path
from typing import Any, Sequence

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


def compute_ph_metrics(y_true, preds, cfg: dict[str, Any],
                       paper_ids: Sequence[Any] | None = None) -> dict[str, Any]:
    """All leaderboard metrics for one pooled set of out-of-fold pH predictions.

    Runs the shared benchmark.metrics.compute_all and renames the secondary-tolerance
    keys to the pH task's naming (acc_within_1ph_* for the shipped 1.0 tolerance),
    so leaderboard listings never inherit the temperature task's acc_within_10c_* name.

    Since ph_v0.3 it also computes the Gaussian soft-accuracy family at the configured
    sigma (score.soft_sigma_ph): micro_soft and soft_top3 need only the labels and
    recommendations; paper_macro_soft additionally needs each record's paper id, so it
    is computed only when paper_ids is supplied (the official evaluator always passes
    them). Legacy hard top-K metrics are unchanged and remain reported.
    """
    ev = cfg["evaluation"]
    m = M.compute_all(y_true, preds, ev["tolerance_ph"], ev["secondary_tolerance_ph"],
                      cfg["macro_groups"])
    key = _secondary_key(cfg)
    for suffix in ("top1", "top3"):
        old = f"acc_within_10c_{suffix}"
        if old in m:
            m[f"{key}_{suffix}"] = m.pop(old)
    sigma = float(cfg["score"].get("soft_sigma_ph", 0.5))
    rows = [{"paper_id": pid, "y_true": float(t), "pred": [float(v) for v in p]}
            for pid, t, p in zip(paper_ids if paper_ids is not None
                                 else range(len(y_true)), y_true, preds)]
    m["micro_soft"] = SM.micro_soft(rows, sigma, 1)
    m["soft_top3"] = SM.micro_soft(rows, sigma, 3)
    if paper_ids is not None:
        m["paper_macro_soft"] = SM.paper_macro_soft(rows, sigma, 1)
        m["group_macro_soft"] = SM.group_macro_soft(
            rows, sigma, lambda v: M.group_of(v, cfg["macro_groups"]), 1)
    return m


def ph_openplastic_score(metrics: dict[str, Any], weights: dict[str, float],
                         scale: float = 100.0) -> float:
    """The pH OpenPlastic Score (ph_v0.3): the soft-accuracy blend.

    Same contract as benchmark.scoring.openplastic_score (drop-in for the verifier),
    with one pH-specific rule: a model whose recommendations resolve no held-out
    comparison has no pairwise evidence at all - that term is dropped and the rest
    renormalise, instead of making the whole score undefined. The resolved share is
    reported alongside as pairwise_resolved_share, so the drop is never silent.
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


def compute_ph_context_metrics(rows: Sequence[dict[str, Any]],
                               pairs: Sequence[Record],
                               exp_of: dict[str, str | None],
                               curves: dict[str, tuple[list[float], list[float]]],
                               ) -> dict[str, Any]:
    """Metrics that need dataset context beyond (label, prediction) arrays.

    - Experiment-balanced pairwise ranking accuracy: the preference implied by the
      recommendation order over each held-out comparison's two tested pH values,
      weighted per comparison and averaged per experiment. Unresolvable pairs (neither
      pH recommended) are excluded; the resolved share is reported with it.
    - Activity retention / normalized regret of the top-1 recommendation on measured
      curves, snapped to the nearest MEASURED pH (no interpolation, nothing fabricated).
    """
    pred_of: dict[str, Sequence[float]] = {}
    for r in rows:
        e = exp_of.get(r["id"])
        if e:
            pred_of[e] = r["pred"]
    out: dict[str, Any] = {}
    if pairs:
        pw = SM.experiment_balanced_pairwise(
            [{"experiment_id": p["experiment_id"], "ph_1": p["ph_1"], "ph_2": p["ph_2"],
              "preferred": p["preferred"], "comparison_weight": p["comparison_weight"]}
             for p in pairs],
            lambda p: pred_of.get(p["experiment_id"]))
        out["pairwise_accuracy_exp_balanced"] = pw["pairwise_accuracy_exp_balanced"]
        out["pairwise_resolved_share"] = pw["resolved_pair_share"]
        out["pairwise_n_experiments"] = float(pw["n_experiments"])
    if curves:
        rets = []
        for r in rows:
            curve = curves.get(exp_of.get(r["id"]))
            if not curve:
                continue
            res = SM.activity_retention(r["pred"][0], curve[0], curve[1])
            if res:
                rets.append(res)
        if rets:
            out["activity_retention"] = sum(x["retention"] for x in rets) / len(rets)
            out["activity_regret_normalized"] = sum(
                1.0 - x["retention"] for x in rets) / len(rets)
            out["retention_n_curves"] = float(len(rets))
    return out
