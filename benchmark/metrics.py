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


def group_of(value: float, groups: Sequence[dict[str, Any]]) -> str | None:
    """Which macro group a temperature belongs to. Bounds are (min, max]."""
    for g in groups:
        if g["min"] < value <= g["max"]:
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
