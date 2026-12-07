"""Alternative and soft evaluation metrics for the optimal-pH task.

Protocol-study library (ph_v0.2 -> candidate ph_v0.3 investigation). Pure functions,
no I/O, no model code: everything consumes plain floats/lists so it can be unit-tested
and applied identically to stored out-of-fold predictions, temperature predictions, or
simulated constant baselines.

Definitions (all "top-k" operate on the recommendation list, best first):

- Gaussian soft score of one recommendation:  S(p, y, sigma) = exp(-(p - y)^2 / (2 sigma^2)).
- Soft Top-K: max over the first K recommendations of S. The continuous analogue of
  hard Top-K ("how good is the best of your K guesses"), with no tolerance cliff.
- Micro Soft Accuracy: mean of Soft Top-1 over records (sample-level).
- Paper-Macro Soft Accuracy: mean over papers of the per-paper mean of Soft Top-1
  (every paper weighs equally regardless of how many records it contributed).
- Group-Macro Soft Accuracy: mean over pH macro groups of the per-group mean of
  Soft Top-1 (groups absent from the evaluation set are skipped).
- Hard Top-K (tolerance): 1 if any of the first K recommendations lies within
  `tol` of the target (the current ph_v0.2 semantics).
- Hard Top-K (exact): 1 if the target is among the first K recommendations
  (traditional top-k; well-defined on the 0.25 pH candidate grid).
- Experiment-balanced pairwise ranking accuracy: per experiment, the comparison-weighted
  accuracy of the model's implied preference between the two tested pH values, then a
  plain mean over experiments (each experiment weighs equally, however many pairs it
  contributed). The implied preference comes from the recommendation order, so the
  metric is computable for ANY system including constants; pairs where neither pH is
  recommended are unresolvable and are excluded, with coverage reported.
- Activity retention / regret: on experiments with a measured activity-vs-pH curve,
  retention = A(p_hat_snapped) / max(A), where p_hat_snapped is the top-1 recommendation
  snapped to the NEAREST MEASURED pH (no interpolation, no values at unmeasured pH).
  Normalized regret = 1 - retention.

Aggregation helpers operate on rows: dicts with at least
{"paper_id", "y_true", "pred": [p1, p2, p3], ...} plus optional keys ("group", "ph").
"""
from __future__ import annotations

import math
import random
from collections import defaultdict
from typing import Any, Callable, Iterable, Sequence


# --------------------------------------------------------------------- soft scores
def gaussian_soft(pred: float, y: float, sigma: float) -> float:
    """S = exp(-|err|^2 / (2 sigma^2)) in (0, 1]; S(0)=1, S(sigma)=e^-0.5."""
    if sigma <= 0:
        raise ValueError("sigma must be > 0")
    err = float(pred) - float(y)
    return math.exp(-(err * err) / (2.0 * sigma * sigma))


def soft_topk(pred: Sequence[float], y: float, sigma: float, k: int = 1) -> float:
    """Best Gaussian soft score among the first k recommendations."""
    if not pred:
        raise ValueError("empty recommendation list")
    return max(gaussian_soft(p, y, sigma) for p in list(pred)[:k])


# ------------------------------------------------------------------- hard top-k
def hard_topk_tol(pred: Sequence[float], y: float, tol: float, k: int = 1) -> float:
    """1 if any of the first k recommendations is within tol of y (current protocol)."""
    return float(any(abs(float(p) - float(y)) <= tol for p in list(pred)[:k]))


def hard_topk_exact(pred: Sequence[float], y: float, k: int = 1) -> float:
    """Traditional top-k: 1 if the target itself is among the first k recommendations."""
    return float(float(y) in [float(p) for p in list(pred)[:k]])


# ---------------------------------------------------------------- regression metrics
def mae(pred: Sequence[float], y: Sequence[float]) -> float:
    return sum(abs(float(p) - float(t)) for p, t in zip(pred, y)) / len(pred)


def rmse(pred: Sequence[float], y: Sequence[float]) -> float:
    return math.sqrt(sum((float(p) - float(t)) ** 2 for p, t in zip(pred, y)) / len(pred))


def median_absolute_error(pred: Sequence[float], y: Sequence[float]) -> float:
    return sorted(abs(float(p) - float(t)) for p, t in zip(pred, y))[len(pred) // 2]


def r2(pred: Sequence[float], y: Sequence[float]) -> float | None:
    """Coefficient of determination of the top-1 prediction. None if y is constant."""
    n = len(y)
    ybar = sum(float(t) for t in y) / n
    ss_tot = sum((float(t) - ybar) ** 2 for t in y)
    if ss_tot <= 0:
        return None
    ss_res = sum((float(p) - float(t)) ** 2 for p, t in zip(pred, y))
    return 1.0 - ss_res / ss_tot


# ----------------------------------------------------------------- averaging schemes
def _soft_rows(rows: Sequence[dict[str, Any]], sigma: float, k: int) -> list[float]:
    return [soft_topk(r["pred"], r["y_true"], sigma, k) for r in rows]


def micro_soft(rows: Sequence[dict[str, Any]], sigma: float, k: int = 1) -> float:
    """Sample-level mean soft score."""
    s = _soft_rows(rows, sigma, k)
    return sum(s) / len(s)


def paper_macro_soft(rows: Sequence[dict[str, Any]], sigma: float, k: int = 1) -> float:
    """Mean over papers of per-paper mean soft score (papers weigh equally)."""
    by_paper: dict[Any, list[float]] = defaultdict(list)
    for r, s in zip(rows, _soft_rows(rows, sigma, k)):
        by_paper[r["paper_id"]].append(s)
    return sum(sum(v) / len(v) for v in by_paper.values()) / len(by_paper)


def group_macro_soft(rows: Sequence[dict[str, Any]], sigma: float,
                     group_of: Callable[[float], str | None], k: int = 1) -> float:
    """Mean over pH macro groups of per-group mean soft score (empty groups skipped)."""
    by_group: dict[str, list[float]] = defaultdict(list)
    for r, s in zip(rows, _soft_rows(rows, sigma, k)):
        g = group_of(float(r["y_true"]))
        if g is not None:
            by_group[g].append(s)
    if not by_group:
        return float("nan")
    return sum(sum(v) / len(v) for v in by_group.values()) / len(by_group)


def micro_hard_tol(rows: Sequence[dict[str, Any]], tol: float, k: int = 1) -> float:
    return sum(hard_topk_tol(r["pred"], r["y_true"], tol, k) for r in rows) / len(rows)


def micro_hard_exact(rows: Sequence[dict[str, Any]], k: int = 1) -> float:
    return sum(hard_topk_exact(r["pred"], r["y_true"], k) for r in rows) / len(rows)


def paper_macro_hard_tol(rows: Sequence[dict[str, Any]], tol: float, k: int = 1) -> float:
    by_paper: dict[Any, list[float]] = defaultdict(list)
    for r in rows:
        by_paper[r["paper_id"]].append(hard_topk_tol(r["pred"], r["y_true"], tol, k))
    return sum(sum(v) / len(v) for v in by_paper.values()) / len(by_paper)


# ------------------------------------------------------- experiment-balanced pairwise
def recommendation_prefers(pred: Sequence[float], ph_a: float, ph_b: float) -> int | None:
    """Model's implied preference from the recommendation order.

    Returns +1 if the model ranks ph_a above ph_b, -1 if below, None if neither pH is
    recommended (unresolvable from a 3-value recommendation alone).
    """
    pred = [float(p) for p in pred]
    ra = pred.index(float(ph_a)) if float(ph_a) in pred else None
    rb = pred.index(float(ph_b)) if float(ph_b) in pred else None
    if ra is not None and rb is not None:
        return 1 if ra < rb else -1
    if ra is not None:
        return 1
    if rb is not None:
        return -1
    return None


def experiment_balanced_pairwise(pairs: Sequence[dict[str, Any]],
                                 pred_of_experiment: Callable[[dict[str, Any]], Sequence[float] | None],
                                 ) -> dict[str, float | int | None]:
    """Comparison-weighted pairwise accuracy, averaged over experiments.

    pairs: rows with {"experiment_id", "ph_1", "ph_2", "preferred", "comparison_weight"}.
    pred_of_experiment(pair) -> the recommendation list for that experiment's
    interaction, or None when the system has no prediction for it (excluded; coverage
    is reported separately).

    Within an experiment, pairs weigh by comparison_weight; across experiments every
    experiment weighs equally. Unresolvable pairs (neither pH recommended) are dropped
    from the numerator and denominator; the resolved share is reported as coverage.
    """
    by_exp: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for p in pairs:
        by_exp[p["experiment_id"]].append(p)

    accs: list[float] = []
    resolved_n = total_n = 0
    for exp, exp_pairs in by_exp.items():
        num = den = 0.0
        for p in exp_pairs:
            pred = pred_of_experiment(p)
            total_n += 1
            if pred is None:
                continue
            pref = recommendation_prefers(pred, p["ph_1"], p["ph_2"])
            if pref is None:
                continue
            resolved_n += 1
            w = float(p.get("comparison_weight") or 1.0)
            den += w
            if (pref > 0) == (int(p["preferred"]) == 1):
                num += w
        if den > 0:
            accs.append(num / den)
    return {
        "pairwise_accuracy_exp_balanced": sum(accs) / len(accs) if accs else None,
        "n_experiments": len(accs),
        "n_experiments_total": len(by_exp),
        "resolved_pair_share": resolved_n / total_n if total_n else None,
    }


# ------------------------------------------------------------- activity regret/retention
def activity_retention(pred_top1: float, curve_ph: Sequence[float],
                       curve_activity: Sequence[float]) -> dict[str, float | None] | None:
    """Retention of measured activity when following the model's top-1 recommendation.

    curve_ph/curve_activity: the MEASURED points of one experiment's primary readout.
    The recommendation is snapped to the nearest measured pH (ties -> lower pH);
    activity is never interpolated or evaluated at unmeasured pH. Returns None when the
    curve cannot support the evaluation (<2 points, non-positive peak, non-finite).
    """
    pts = [(float(p), float(a)) for p, a in zip(curve_ph, curve_activity)
           if a is not None and math.isfinite(float(a))]
    if len(pts) < 2:
        return None
    a_star = max(a for _, a in pts)
    if a_star <= 0:
        return None
    p_hat = float(pred_top1)
    # nearest measured pH; ties resolve to the lower pH for determinism
    p_snap = min(pts, key=lambda pa: (abs(pa[0] - p_hat), pa[0]))[0]
    a_hat = dict(pts)[p_snap]
    retention = a_hat / a_star
    return {
        "retention": retention,
        "regret_normalized": 1.0 - retention,
        "abs_regret": a_star - a_hat,
        "p_hat": p_hat,
        "p_snapped": p_snap,
        "p_optimum": max(pts, key=lambda pa: (pa[1], -pa[0]))[0],
    }


# ------------------------------------------------------------------ uncertainty
def paper_clustered_bootstrap(rows: Sequence[dict[str, Any]], stat: Callable[[list], float],
                              n_boot: int = 2000, seed: int = 0,
                              alpha: float = 0.05) -> dict[str, Any]:
    """Percentile CI for stat(rows) under resampling of PAPERS with replacement.

    All records of a paper move together, so the resampling reflects the dominant
    uncertainty of this dataset (a few papers contribute most records).
    """
    by_paper: dict[Any, list] = defaultdict(list)
    for r in rows:
        by_paper[r["paper_id"]].append(r)
    papers = list(by_paper.values())
    rng = random.Random(seed)
    stats = []
    for _ in range(n_boot):
        sample = [r for p in (papers[rng.randrange(len(papers))] for _ in papers) for r in p]
        stats.append(stat(sample))
    stats.sort()
    lo = stats[int(math.floor(alpha / 2 * len(stats)))]
    hi = stats[int(math.ceil((1 - alpha / 2) * len(stats))) - 1]
    point = stat(list(rows))
    return {
        "point": point,
        "ci_low": lo,
        "ci_high": hi,
        "ci_width": hi - lo,
        "n_papers": len(papers),
        "n_records": len(rows),
        "n_boot": n_boot,
        "seed": seed,
    }


def paired_paper_bootstrap(rows_a: Sequence[dict[str, Any]], rows_b: Sequence[dict[str, Any]],
                           stat: Callable[[list], float], n_boot: int = 2000,
                           seed: int = 0) -> dict[str, Any]:
    """Bootstrap distribution of stat(A) - stat(B) with paper clusters held together.

    Both systems are resampled on the SAME paper draws, so the difference is paired.
    `stat` receives the rows of one system; the two row lists must be paper-aligned
    (same paper ids). Returns the point difference and P(delta > 0).
    """
    pa: dict[Any, list] = defaultdict(list)
    pb: dict[Any, list] = defaultdict(list)
    for r in rows_a:
        pa[r["paper_id"]].append(r)
    for r in rows_b:
        pb[r["paper_id"]].append(r)
    assert set(pa) == set(pb), "systems must be evaluated on the same papers"
    papers = sorted(pa)
    rng = random.Random(seed)
    deltas = []
    for _ in range(n_boot):
        draw = [papers[rng.randrange(len(papers))] for _ in papers]
        a = [r for p in draw for r in pa[p]]
        b = [r for p in draw for r in pb[p]]
        deltas.append(stat(a) - stat(b))
    deltas.sort()
    d0 = stat(list(rows_a)) - stat(list(rows_b))
    n_pos = sum(1 for d in deltas if d > 0)
    return {
        "delta_point": d0,
        "ci_low": deltas[int(0.025 * len(deltas))],
        "ci_high": deltas[int(math.ceil(0.975 * len(deltas))) - 1],
        "p_delta_positive": n_pos / len(deltas),
        "n_boot": n_boot,
        "seed": seed,
    }


def spearman(x: Sequence[float], y: Sequence[float]) -> float | None:
    """Spearman rank correlation with average ranks for ties; None if degenerate."""
    if len(x) != len(y) or len(x) < 3:
        return None

    def ranks(v: Sequence[float]) -> list[float]:
        order = sorted(range(len(v)), key=lambda i: v[i])
        out = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2 + 1
            for t in range(i, j + 1):
                out[order[t]] = avg
            i = j + 1
        return out

    rx, ry = ranks(list(x)), ranks(list(y))
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if dx == 0 or dy == 0:
        return None
    return num / (dx * dy)


def kendall_tau(a: Sequence[float], b: Sequence[float]) -> float | None:
    """Kendall's tau between two rankings given as score lists (same order)."""
    n = len(a)
    if n < 2 or len(b) != n:
        return None
    conc = disc = 0
    for i in range(n):
        for j in range(i + 1, n):
            sa = (a[i] > a[j]) - (a[i] < a[j])
            sb = (b[i] > b[j]) - (b[i] < b[j])
            if sa * sb > 0:
                conc += 1
            elif sa * sb < 0:
                disc += 1
    denom = n * (n - 1) / 2
    if denom == 0:
        return None
    return (conc - disc) / denom
