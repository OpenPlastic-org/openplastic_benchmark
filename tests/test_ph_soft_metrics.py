"""Unit tests for the pH protocol-study metric library (benchmark/ph_soft_metrics.py)."""
import math

import pytest

from benchmark.ph_soft_metrics import (
    activity_retention,
    experiment_balanced_pairwise,
    gaussian_soft,
    group_macro_soft,
    hard_topk_exact,
    hard_topk_tol,
    kendall_tau,
    mae,
    median_absolute_error,
    micro_soft,
    paper_clustered_bootstrap,
    paper_macro_soft,
    paired_paper_bootstrap,
    recommendation_prefers,
    r2,
    rmse,
    soft_topk,
    spearman,
)


# ------------------------------------------------------------------------- soft
def test_gaussian_soft_known_values():
    assert gaussian_soft(7.0, 7.0, 0.5) == 1.0
    assert gaussian_soft(7.5, 7.0, 0.5) == pytest.approx(math.exp(-0.5))   # one 0.5 step
    assert gaussian_soft(8.0, 7.0, 0.5) == pytest.approx(math.exp(-2.0))   # two 0.5 steps
    assert gaussian_soft(7.5, 7.0, 0.25) == pytest.approx(math.exp(-2.0))
    assert gaussian_soft(7.5, 7.0, 0.75) == pytest.approx(math.exp(-0.5 * (0.5 / 0.75) ** 2))
    assert gaussian_soft(7.0, 7.0, 0.5) > gaussian_soft(7.5, 7.0, 0.5)


def test_gaussian_soft_rejects_bad_sigma():
    with pytest.raises(ValueError):
        gaussian_soft(7.0, 7.0, 0.0)
    with pytest.raises(ValueError):
        gaussian_soft(7.0, 7.0, -1.0)


def test_soft_topk_takes_best_of_first_k():
    pred = [9.0, 6.0, 7.0]
    y = 7.0
    assert soft_topk(pred, y, 0.5, k=1) == pytest.approx(gaussian_soft(9.0, 7.0, 0.5))
    assert soft_topk(pred, y, 0.5, k=3) == 1.0
    assert soft_topk(pred, y, 0.5, k=2) == pytest.approx(gaussian_soft(6.0, 7.0, 0.5))


# ------------------------------------------------------------------------- hard
def test_hard_topk_tol_and_exact():
    pred, y = [7.5, 6.0, 9.0], 8.0
    assert hard_topk_tol(pred, y, 0.5, k=1) == 1.0      # |7.5-8| = 0.5 -> hit
    assert hard_topk_exact(pred, y, k=3) == 0.0          # 8.0 never recommended
    assert hard_topk_exact([8.0, 6.0, 9.0], 8.0, k=1) == 1.0


# ------------------------------------------------------------------ regression
def test_regression_metrics():
    pred, y = [7.0, 8.0, 9.5], [7.0, 7.5, 9.0]
    assert mae(pred, y) == pytest.approx((0 + 0.5 + 0.5) / 3)
    assert rmse(pred, y) == pytest.approx(math.sqrt((0 + 0.25 + 0.25) / 3))
    assert median_absolute_error(pred, y) == pytest.approx(0.5)


def test_r2_perfect_and_constant():
    y = [6.0, 7.0, 9.0]
    assert r2(list(y), y) == pytest.approx(1.0)
    assert r2([7.0, 7.0, 7.0], y) < 0
    assert r2([7.0, 7.0, 7.0], [7.0, 7.0, 7.0]) is None


# ------------------------------------------------------------------ averaging
def _rows():
    # paper A: 3 records, paper B: 1 record. The B record is perfect, A is half off.
    return [
        {"paper_id": "A", "y_true": 7.0, "pred": [7.5, 6.5, 8.0]},
        {"paper_id": "A", "y_true": 7.0, "pred": [7.5, 6.5, 8.0]},
        {"paper_id": "A", "y_true": 7.0, "pred": [7.5, 6.5, 8.0]},
        {"paper_id": "B", "y_true": 7.0, "pred": [7.0, 6.0, 8.0]},
    ]


def test_micro_vs_paper_macro_diverge_on_imbalanced_papers():
    rows = _rows()
    sigma = 0.5
    micro = micro_soft(rows, sigma)
    macro = paper_macro_soft(rows, sigma)
    half = math.exp(-0.5)
    assert micro == pytest.approx((3 * half + 1.0) / 4)
    assert macro == pytest.approx((half + 1.0) / 2)
    assert macro > micro  # the perfect small paper weighs more under macro


def test_group_macro_skips_missing_groups_and_uses_y_true():
    rows = [
        {"paper_id": "A", "y_true": 7.0, "pred": [7.0, 6.0, 8.0]},   # near_neutral
        {"paper_id": "B", "y_true": 9.0, "pred": [9.0, 8.0, 7.0]},   # alkaline
        {"paper_id": "C", "y_true": 5.0, "pred": [5.0, 6.0, 7.0]},   # acidic
    ]
    groups = {0.0: "acidic", 6.5: "near_neutral", 7.5: "mildly_alkaline", 8.5: "alkaline"}

    def group_of(y):
        for lo in sorted(groups, reverse=True):
            if y > lo:
                return groups[lo]
        return groups[0.0]

    # mildly_alkaline is empty -> skipped, not counted as zero
    assert group_macro_soft(rows, 0.5, group_of) == pytest.approx(1.0)
    rows[2]["pred"] = [7.0, 6.0, 8.0]  # acidic top-1 now 2.0 off
    assert group_macro_soft(rows, 0.5, group_of) == pytest.approx(
        (1.0 + 1.0 + math.exp(-8.0)) / 3)


# -------------------------------------------------------------------- pairwise
def test_recommendation_prefers_rules():
    assert recommendation_prefers([7.0, 8.0, 9.0], 8.0, 7.0) == -1   # 7.0 ranked higher
    assert recommendation_prefers([7.0, 8.0, 9.0], 9.0, 7.0) == -1
    assert recommendation_prefers([7.0, 8.0, 9.0], 7.0, 9.0) == 1
    assert recommendation_prefers([7.0, 8.0, 9.0], 6.0, 5.0) is None  # neither recommended
    assert recommendation_prefers([7.0, 8.0, 9.0], 6.0, 7.0) == -1    # only 7.0 recommended


def test_experiment_balanced_pairwise_weights_and_coverage():
    pairs = [
        # experiment 1: one pair, weight 1.0, correct preference
        {"experiment_id": "e1", "ph_1": 8.0, "ph_2": 6.0, "preferred": 1, "comparison_weight": 1.0},
        # experiment 2: two pairs, weights 0.5 each; model right on one, wrong on one
        {"experiment_id": "e2", "ph_1": 9.0, "ph_2": 7.0, "preferred": 1, "comparison_weight": 0.5},
        {"experiment_id": "e2", "ph_1": 7.0, "ph_2": 5.0, "preferred": 1, "comparison_weight": 0.5},
        # experiment 3: unresolvable (neither pH recommended)
        {"experiment_id": "e3", "ph_1": 4.0, "ph_2": 3.0, "preferred": 1, "comparison_weight": 1.0},
    ]
    preds = {"e1": [8.0, 7.0, 6.0], "e2": [7.0, 5.0, 9.0], "e3": [10.0, 11.0, 9.0]}
    out = experiment_balanced_pairwise(pairs, lambda p: preds[p["experiment_id"]])
    # e1: 1.0 correct; e2: (0.5 wrong + 0.5 right)/1.0 = 0.5; e3 dropped
    assert out["pairwise_accuracy_exp_balanced"] == pytest.approx((1.0 + 0.5) / 2)
    assert out["n_experiments"] == 2
    assert out["n_experiments_total"] == 3
    assert out["resolved_pair_share"] == pytest.approx(3 / 4)


def test_experiment_balanced_pairwise_missing_prediction_excluded():
    pairs = [{"experiment_id": "e1", "ph_1": 8.0, "ph_2": 6.0, "preferred": 1,
              "comparison_weight": 1.0}]
    out = experiment_balanced_pairwise(pairs, lambda p: None)
    assert out["pairwise_accuracy_exp_balanced"] is None
    assert out["resolved_pair_share"] == 0.0


# ------------------------------------------------------------- activity curves
def test_activity_retention_snaps_without_interpolating():
    curve_ph = [6.0, 7.0, 8.0]
    curve_act = [0.1, 0.5, 1.0]
    out = activity_retention(7.6, curve_ph, curve_act)     # snaps to 8.0? no: |7.6-7.5|...
    # 7.6 is closer to 7.5 (absent) -> nearest MEASURED is 8.0 (0.4) vs 7.0 (0.6)
    assert out["p_snapped"] == 8.0
    assert out["retention"] == pytest.approx(1.0)
    out2 = activity_retention(6.9, curve_ph, curve_act)    # nearest measured: 7.0
    assert out2["p_snapped"] == 7.0
    assert out2["retention"] == pytest.approx(0.5)
    assert out2["regret_normalized"] == pytest.approx(0.5)


def test_activity_retention_tie_breaks_to_lower_ph_and_rejects_degenerate():
    curve_ph, curve_act = [7.0, 8.0], [1.0, 1.0]
    out = activity_retention(7.5, curve_ph, curve_act)     # equidistant -> 7.0
    assert out["p_snapped"] == 7.0
    assert activity_retention(7.0, [7.0], [1.0]) is None            # <2 points
    assert activity_retention(7.0, [7.0, 8.0], [0.0, 0.0]) is None  # no positive peak
    assert activity_retention(7.0, [7.0, 8.0], [None, 1.0]) is None  # only 1 valid point
    ok = activity_retention(7.0, [6.0, 7.0, 8.0], [None, 1.0, 0.5])
    assert ok is not None and ok["p_snapped"] == 7.0 and ok["retention"] == 1.0


# ----------------------------------------------------------------- uncertainty
def test_paper_clustered_bootstrap_is_seeded_and_paper_intact():
    rows = []
    for i in range(20):
        rows.extend({"paper_id": f"p{i}", "y_true": 7.0,
                     "pred": [7.0 if i % 2 else 9.0, 6.0, 8.0]} for _ in range(3))
    stat = lambda rs: sum(1.0 if r["pred"][0] == 7.0 else 0.0 for r in rs) / len(rs)
    a = paper_clustered_bootstrap(rows, stat, n_boot=200, seed=7)
    b = paper_clustered_bootstrap(rows, stat, n_boot=200, seed=7)
    assert a == b
    assert a["n_papers"] == 20 and a["n_records"] == 60
    assert a["point"] == pytest.approx(0.5)
    assert a["ci_low"] <= a["point"] <= a["ci_high"]


def test_paired_bootstrap_pairs_same_paper_draws():
    rows_a = [{"paper_id": f"p{i}", "y_true": 7.0, "pred": [7.0, 6.0, 8.0]} for i in range(10)]
    rows_b = [{"paper_id": f"p{i}", "y_true": 7.0, "pred": [9.0, 6.0, 8.0]} for i in range(10)]
    stat = lambda rs: sum(1.0 if r["pred"][0] == 7.0 else 0.0 for r in rs) / len(rs)
    out = paired_paper_bootstrap(rows_a, rows_b, stat, n_boot=300, seed=3)
    assert out["delta_point"] == pytest.approx(1.0)
    assert out["p_delta_positive"] == 1.0


# -------------------------------------------------------------- correlations
def test_spearman_and_kendall_sanity():
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert spearman([1, 2, 3, 4], [40, 30, 20, 10]) == pytest.approx(-1.0)
    assert kendall_tau([3, 1, 2], [30, 10, 20]) == pytest.approx(1.0)
    assert kendall_tau([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)
    assert spearman([1, 1, 1], [1, 2, 3]) is None
