"""Metric definitions for the OpenPlastic temperature benchmark.

Every metric is computed from one array of true temperatures and one array of ranked
recommendations, shape (n_samples, k).
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np


def _abs_err(y_true: np.ndarray, preds: np.ndarray) -> np.ndarray:
    return np.abs(preds - y_true[:, None])


def top_k_hits(y_true: np.ndarray, preds: np.ndarray, tolerance: float) -> np.ndarray:
    """Boolean (n, k): is the i-th recommendation within tolerance of the target."""
    return _abs_err(y_true, preds) <= tolerance


def top_k_accuracy(y_true: np.ndarray, preds: np.ndarray, k: int,
                   tolerance: float) -> float:
    """Share of samples where at least one of the first k recommendations is correct."""
    if len(y_true) == 0:
        return float("nan")
    return float(top_k_hits(y_true, preds, tolerance)[:, :k].any(axis=1).mean())


def top_k_min_mae(y_true: np.ndarray, preds: np.ndarray, k: int) -> float:
    """Mean of the smallest absolute error among the first k recommendations."""
    if len(y_true) == 0:
        return float("nan")
    return float(_abs_err(y_true, preds)[:, :k].min(axis=1).mean())


def top1_mae(y_true: np.ndarray, preds: np.ndarray) -> float:
    return top_k_min_mae(y_true, preds, 1)


def top1_rmse(y_true: np.ndarray, preds: np.ndarray) -> float:
    if len(y_true) == 0:
        return float("nan")
    return float(math.sqrt(float(((preds[:, 0] - y_true) ** 2).mean())))


# ------------------------------------------------- continuous regression metrics
# Single-prediction regression metrics (pH protocol ph_v0.5). `y_true` and `preds`
# are one-dimensional arrays of the same length; no ranking, tolerance or grid is
# involved anywhere in this block.

def mae(y_true: np.ndarray, preds: np.ndarray) -> float:
    """Mean absolute error, in label units."""
    if len(y_true) == 0:
        return float("nan")
    return float(np.abs(preds - y_true).mean())


def rmse(y_true: np.ndarray, preds: np.ndarray) -> float:
    """Root mean squared error, in label units."""
    if len(y_true) == 0:
        return float("nan")
    return float(math.sqrt(float(((preds - y_true) ** 2).mean())))


def r_squared(y_true: np.ndarray, preds: np.ndarray) -> float:
    """Coefficient of determination against the mean of the true labels.

    Undefined (NaN) when the true labels have zero variance: there is no variance
    to explain, and inventing 0.0 or 1.0 would both lie.
    """
    if len(y_true) == 0:
        return float("nan")
    ss_res = float(((preds - y_true) ** 2).sum())
    ss_tot = float(((y_true - y_true.mean()) ** 2).sum())
    if ss_tot == 0.0:
        return float("nan")
    return 1.0 - ss_res / ss_tot


def pearson(y_true: np.ndarray, preds: np.ndarray) -> float:
    """Pearson correlation between predictions and labels (NaN if either is constant)."""
    if len(y_true) == 0:
        return float("nan")
    yc, pc = y_true - y_true.mean(), preds - preds.mean()
    denom = math.sqrt(float((yc ** 2).sum()) * float((pc ** 2).sum()))
    if denom == 0.0:
        return float("nan")
    return float((yc * pc).sum() / denom)


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Ranks 1..n with average ranks for ties (Spearman's convention)."""
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    sorted_vals = values[order]
    i = 0
    while i < len(values):
        j = i
        while j + 1 < len(values) and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def spearman(y_true: np.ndarray, preds: np.ndarray) -> float:
    """Spearman rank correlation (Pearson on average ranks; NaN if either is constant)."""
    if len(y_true) == 0:
        return float("nan")
    return pearson(_average_ranks(np.asarray(y_true, dtype=float)),
                   _average_ranks(np.asarray(preds, dtype=float)))


def balanced_mae(y_true: np.ndarray, preds: np.ndarray,
                 groups: Sequence[dict[str, Any]]) -> tuple[float, dict[str, dict]]:
    """Mean of per-group MAEs with equal weight per group (pH ph_v0.5 Balanced MAE).

    Groups are the label's group (which regime a record belongs to), not the
    prediction's. Empty groups are skipped rather than scored as zero - a group with
    no held-out samples carries no information - but they are REPORTED here with
    n = 0 and mae = None so nothing is silently omitted; the caller surfaces the
    empty list alongside the value.
    """
    per: dict[str, dict] = {}
    for g in groups:
        mask = np.array([group_of(float(v), [g]) is not None for v in y_true])
        per[g["name"]] = {
            "n": int(mask.sum()),
            "mae": mae(y_true[mask], preds[mask]) if mask.any() else None,
        }
    vals = [d["mae"] for d in per.values() if d["mae"] is not None]
    return (float(np.mean(vals)) if vals else float("nan")), per


def group_of(value: float, groups: Sequence[dict[str, Any]]) -> str | None:
    """Which macro group a value belongs to.

    Default bounds are (min, max] — the temperature protocol's convention, unchanged.
    A group may override either side explicitly with "min_inclusive" / "max_inclusive"
    flags (the pH ph_v0.5 balanced groups use them: Middle is [5, 9] inclusive on both
    ends, so 9.0 stays Middle while alkaline is strictly above 9).
    """
    for g in groups:
        lo_ok = value >= g["min"] if g.get("min_inclusive") else value > g["min"]
        hi_ok = value <= g["max"] if g.get("max_inclusive", True) else value < g["max"]
        if lo_ok and hi_ok:
            return g["name"]
    return None


def macro_top_k_accuracy(y_true: np.ndarray, preds: np.ndarray, k: int,
                         tolerance: float, groups: Sequence[dict[str, Any]]
                         ) -> tuple[float, dict[str, float]]:
    """Top-k accuracy per temperature group, averaged with equal weight.

    Empty groups are skipped rather than counted as zero: a group with no test samples
    carries no information, and scoring it as a failure would punish models for the
    dataset's composition.
    """
    per_group: dict[str, float] = {}
    for g in groups:
        mask = np.array([group_of(float(v), [g]) is not None for v in y_true])
        if not mask.any():
            continue
        per_group[g["name"]] = top_k_accuracy(y_true[mask], preds[mask], k, tolerance)
    if not per_group:
        return float("nan"), {}
    return float(np.mean(list(per_group.values()))), per_group


def macro_top1_mae(y_true: np.ndarray, preds: np.ndarray,
                   groups: Sequence[dict[str, Any]]) -> float:
    vals = []
    for g in groups:
        mask = np.array([group_of(float(v), [g]) is not None for v in y_true])
        if mask.any():
            vals.append(top1_mae(y_true[mask], preds[mask]))
    return float(np.mean(vals)) if vals else float("nan")


def compute_all(y_true: np.ndarray, preds: np.ndarray, tolerance: float,
                secondary_tolerance: float, groups: Sequence[dict[str, Any]]) -> dict:
    """Every leaderboard metric for one pooled set of out-of-fold predictions."""
    out: dict[str, Any] = {}
    for k in (1, 2, 3):
        out[f"micro_top{k}"] = top_k_accuracy(y_true, preds, k, tolerance)
        macro, per_group = macro_top_k_accuracy(y_true, preds, k, tolerance, groups)
        out[f"macro_top{k}"] = macro
        out[f"macro_top{k}_per_group"] = per_group
    out["top1_mae"] = top1_mae(y_true, preds)
    out["top1_rmse"] = top1_rmse(y_true, preds)
    out["macro_top1_mae"] = macro_top1_mae(y_true, preds, groups)
    out["top2_min_mae"] = top_k_min_mae(y_true, preds, 2)
    out["top3_min_mae"] = top_k_min_mae(y_true, preds, 3)
    out["acc_within_10c_top1"] = top_k_accuracy(y_true, preds, 1, secondary_tolerance)
    out["acc_within_10c_top3"] = top_k_accuracy(y_true, preds, 3, secondary_tolerance)
    out["n_samples"] = int(len(y_true))
    return out


def breakdown(y_true: np.ndarray, preds: np.ndarray, keys: Sequence[Any],
              tolerance: float, min_n: int = 5) -> dict[str, dict[str, float]]:
    """Top-k accuracy and MAE sliced by an arbitrary key (polymer, paper, group)."""
    out: dict[str, dict[str, float]] = {}
    arr = np.asarray([str(k) for k in keys])
    for key in sorted(set(arr)):
        m = arr == key
        if m.sum() < min_n:
            continue
        out[key] = {
            "n": int(m.sum()),
            "top1": top_k_accuracy(y_true[m], preds[m], 1, tolerance),
            "top3": top_k_accuracy(y_true[m], preds[m], 3, tolerance),
            "top1_mae": top1_mae(y_true[m], preds[m]),
        }
    return out


def pairwise_accuracy(correct: Sequence[bool]) -> float:
    """Optional diagnostic: share of held-out comparisons ordered correctly."""
    vals = [bool(c) for c in correct if c is not None]
    return float(np.mean(vals)) if vals else float("nan")


def breakdown_regression(y_true: np.ndarray, preds: np.ndarray, keys: Sequence[Any],
                         min_n: int = 5) -> dict[str, dict[str, float]]:
    """MAE and RMSE sliced by an arbitrary key (polymer, paper, label source)."""
    out: dict[str, dict[str, float]] = {}
    arr = np.asarray([str(k) for k in keys])
    for key in sorted(set(arr)):
        m = arr == key
        if m.sum() < min_n:
            continue
        out[key] = {
            "n": int(m.sum()),
            "mae": mae(y_true[m], preds[m]),
            "rmse": rmse(y_true[m], preds[m]),
        }
    return out


def mean_and_spread(per_repeat: list[dict[str, Any]], key: str) -> tuple[float, float]:
    """Average a metric across repeats, with the spread as an uncertainty estimate.

    Repeats re-split the same papers, so they are not independent samples; the spread
    describes sensitivity to the split, not a confidence interval on new data.
    """
    vals = [r[key] for r in per_repeat
            if key in r and r[key] is not None and not (
                isinstance(r[key], float) and math.isnan(r[key]))]
    if not vals:
        return float("nan"), float("nan")
    return float(np.mean(vals)), float(np.std(vals))
