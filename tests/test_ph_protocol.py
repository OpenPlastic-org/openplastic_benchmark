"""Tests for the optimal-pH evaluation protocol (benchmark/ph_config.yaml + ph_task).

The pH task reuses the temperature machinery's metric and split code unchanged; these
tests pin the pH-specific bindings: config sanity for the ph_v0.5 continuous-regression
protocol, dataset/config consistency, the audited balanced-group counts, prediction-
sample cleanliness, full-split leakage, and regression-metric/validator behaviour in
pH units. The frozen temperature config must not change.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmark import metrics as M                                    # noqa: E402
from benchmark.ph_task import (PH_OUTCOME_FIELDS,  # noqa: E402
                               compute_ph_regression_metrics, load_ph_config,
                               load_ph_dataset, load_ph_splits, ph_openplastic_score,
                               ph_regression_score, to_prediction_sample,
                               validate_ph_continuous_prediction)
from benchmark.splits import check_no_leakage, iter_folds, partition  # noqa: E402
from benchmark.validation import ValidationError                      # noqa: E402

PH_DIR = ROOT / "dataset" / "ph" / "v0.2.0"
requires_ph = pytest.mark.skipif(not PH_DIR.exists(), reason="pH dataset not built")

CFG = load_ph_config()
TAU = CFG["score"]["tau_ph"]

# results directory -> the protocol that published it (immutability pins).
PUBLISHED_PROTOCOLS = {
    "v0.1.0": "ph_v0.2", "v0.2.0": "ph_v0.3", "v0.3.0": "ph_v0.4", "v0.4.0": "ph_v0.5",
}

# Audited on dataset v0.2.0 (research/ph_benchmark/PHASE12_REGRESSION_PROTOCOL_STUDY.md);
# the user confirmed these cuts after seeing the counts.
AUDITED_GROUPS = {
    "acidic": (12, 6), "middle": (1912, 239), "alkaline": (59, 34),
}


# --------------------------------------------------------------------- config sanity
class TestPhConfig:
    def test_weights_sum_to_one(self):
        assert math.isclose(sum(CFG["score"]["weights"].values()), 1.0)

    def test_results_version_is_its_own_axis(self):
        # Results directories are versioned independently of the dataset (a protocol
        # change bumps results even on an unchanged dataset).
        assert CFG["results_version"] != CFG["dataset_version"]
        assert CFG["protocol_version"] == "ph_v0.5"
        assert CFG["results_version"] == "v0.4.0"

    def test_published_archives_are_immutable(self):
        for version, protocol in PUBLISHED_PROTOCOLS.items():
            models = ROOT / "results" / "ph" / version / "models"
            if not models.exists():
                continue
            for f in models.glob("*.json"):
                r = json.loads(f.read_text())
                assert r["evaluation"]["protocol_version"] == protocol, (
                    f"the published {version} archive was modified")

    def test_continuous_prediction_contract(self):
        task = CFG["task"]
        assert task["n_recommendations"] == 1, "ph_v0.5: exactly one prediction"
        assert "ph_grid" not in task, "ph_v0.5 removed the prediction grid"
        assert task["prediction"]["kind"] == "continuous"
        assert task["prediction"]["ph_min"] == 0.0
        assert task["prediction"]["ph_max"] == 14.0
        assert "tolerance_ph" not in CFG["evaluation"], "ph_v0.5 removed tolerances"
        assert "soft_sigma_ph" not in CFG["score"], "ph_v0.5 removed soft accuracy"

    def test_groups_tile_the_ph_range_with_explicit_boundaries(self):
        groups = CFG["macro_groups"]
        assert groups[0]["min"] == 0.0
        for a, b in zip(groups, groups[1:]):
            assert a["max"] == b["min"], "groups must be contiguous"
        assert groups[-1]["max"] >= 14.0
        assert len({g["name"] for g in groups}) == len(groups)
        # The candidate cuts: Acidic < 5, Middle 5-9 INCLUSIVE, Alkaline > 9.
        assert [g["name"] for g in groups] == ["acidic", "middle", "alkaline"]
        assert groups[0]["max_inclusive"] is False
        assert groups[1]["min_inclusive"] is True and groups[1]["max_inclusive"] is True
        assert groups[2]["min_inclusive"] is False

    def test_temperature_config_untouched_by_ph_block(self):
        temp_cfg = (ROOT / "benchmark" / "config.yaml").read_text()
        assert "ph_grid" not in temp_cfg and "tolerance_ph" not in temp_cfg
        # The shared group_of default must stay (min, max] - the temperature protocol
        # relies on it.
        assert M.group_of(6.5, [{"name": "g", "min": 0.0, "max": 6.5}]) == "g"
        assert M.group_of(0.0, [{"name": "g", "min": 0.0, "max": 6.5}]) is None

    def test_leaderboard_lists_reference_computable_keys(self):
        rng = np.random.default_rng(0)
        y = rng.uniform(4.0, 10.0, size=30)
        p = y + rng.normal(0, 1.0, size=30)
        keys = set(compute_ph_regression_metrics(y, p, CFG))
        # Added by the evaluator itself, not by compute_ph_regression_metrics:
        #   openplastic_score - run-level; lift_over_prior / skill_vs_prior - derived
        #   by tools/make_ph_leaderboard.py from leaderboard.reference_submission.
        keys |= {"openplastic_score", "submission_name",
                 "train_seconds", "predict_seconds", "peak_memory_mb"}
        derived = {"lift_over_prior", "skill_vs_prior"}
        for name in ("descending_metrics", "ascending_metrics"):
            for k in CFG["leaderboard"][name]:
                if k in derived:
                    assert CFG["leaderboard"].get("reference_submission"), (
                        f"{k} ranked but no reference_submission declared")
                else:
                    assert k in keys, k


# ------------------------------------------------------------------- dataset binding
@requires_ph
class TestDatasetAgainstConfig:
    def setup_method(self):
        self.data = load_ph_dataset(CFG["dataset_version"])

    def test_every_label_lands_in_exactly_one_group(self):
        for r in self.data.optimal:
            g = [x["name"] for x in CFG["macro_groups"]
                 if M.group_of(float(r["best_ph"]), [x]) is not None]
            assert len(g) == 1, (r.id, r["best_ph"])

    def test_group_boundaries_are_the_confirmed_cuts(self):
        # 5.0 and 9.0 belong to Middle; acidic is strictly below 5, alkaline strictly
        # above 9.
        g = lambda v: M.group_of(v, CFG["macro_groups"])
        assert g(4.999) == "acidic" and g(0.0) == "acidic"
        assert g(5.0) == "middle" and g(7.0) == "middle" and g(9.0) == "middle"
        assert g(9.001) == "alkaline" and g(14.0) == "alkaline"

    def test_balanced_group_counts_match_the_audit(self):
        """The ph_v0.5 groups were frozen AFTER this count audit (the user confirmed
        the cuts once the true label/paper counts were known - the tiny acidic group
        is a property of the data, and model ranking was verified invariant under
        alternative cuts)."""
        by_group: dict[str, list] = {g["name"]: [] for g in CFG["macro_groups"]}
        for r in self.data.optimal:
            by_group[M.group_of(float(r["best_ph"]), CFG["macro_groups"])].append(r)
        for name, (n_labels, n_papers) in AUDITED_GROUPS.items():
            rows = by_group[name]
            assert len(rows) == n_labels, (name, len(rows))
            assert len({r.paper_id for r in rows}) == n_papers, name

    def test_prediction_samples_are_clean(self):
        for r in self.data.optimal[:200] + self.data.pairs[:200]:
            sample = to_prediction_sample(r)
            assert not (set(sample) & PH_OUTCOME_FIELDS)
            for ident in ("id", "paper_id", "doi", "paper_year", "experiment_id"):
                assert ident not in sample
            assert "features" in sample

    def test_pazy_sweep_not_leaked_through_features(self):
        schema = set(json.loads((PH_DIR / "feature_schema.json").read_text())
                     ["input_features"])
        assert "ph" not in schema and "best_ph" not in schema


# --------------------------------------------------------------------------- splits
@requires_ph
class TestSplits:
    def setup_method(self):
        self.data = load_ph_dataset(CFG["dataset_version"])
        self.splits = load_ph_splits(CFG["dataset_version"])

    def test_every_fold_is_leak_free_on_real_data(self):
        """The benchmark's core guarantee, enforced over ALL repeats x folds."""
        for repeat, fold, test_papers in iter_folds(self.splits):
            train_opt, test_opt = partition(self.data.optimal, test_papers)
            train_pair, _ = partition(self.data.pairs, test_papers)
            check_no_leakage(train_opt, train_pair, test_opt)

    def test_folds_partition_all_papers_exactly_once(self):
        papers = self.data.papers
        for rep in self.splits["repeats"]:
            seen = []
            for f in rep["folds"]:
                seen.extend(f["test_papers"])
            assert sorted(seen) == sorted(papers)

    @requires_ph
    def test_pooled_repeat_covers_every_label_so_no_group_is_empty(self):
        """The shipped folds partition all papers once per repeat, so each pooled
        repeat covers every label - the balanced-MAE groups cannot be empty in an
        official run (the empty-group policy exists for defensive robustness only)."""
        for rep in self.splits["repeats"]:
            tp = set()
            for f in rep["folds"]:
                tp |= set(f["test_papers"])
            rows = [r for r in self.data.optimal if r.paper_id in tp]
            assert len(rows) == len(self.data.optimal)
            counts = {g["name"]: sum(1 for r in rows
                                     if M.group_of(float(r["best_ph"]),
                                                   [g]) is not None)
                      for g in CFG["macro_groups"]}
            assert all(v > 0 for v in counts.values()), counts


# --------------------------------------------------------------------------- metrics
class TestRegressionMetrics:
    y = np.array([7.0, 9.0, 5.0, 8.0])
    p = np.array([8.0, 10.0, 5.5, 7.0])

    def test_mae_rmse_in_ph_units(self):
        assert M.mae(self.y, self.p) == pytest.approx(np.abs(self.p - self.y).mean())
        assert M.rmse(self.y, self.p) == pytest.approx(
            math.sqrt(((self.p - self.y) ** 2).mean()))

    def test_r2_hand_value(self):
        # ss_res = 1+1+0.25+1 = 3.25; ss_tot = 0.0625+3.0625+5.0625+0.5625 = 8.75.
        assert M.r_squared(self.y, self.p) == pytest.approx(22.0 / 35.0)

    def test_r2_undefined_for_constant_labels(self):
        assert math.isnan(M.r_squared(np.array([7.0, 7.0]), np.array([7.1, 6.9])))

    def test_pearson_bounds_and_sign(self):
        assert M.pearson(self.y, self.p) == pytest.approx(0.8660495, abs=1e-6)
        assert M.pearson(self.y, -self.p) == pytest.approx(-0.8660495, abs=1e-6)
        assert math.isnan(M.pearson(np.array([7.0, 7.0]), np.array([1.0, 2.0])))

    def test_spearman_handles_ties_with_average_ranks(self):
        # Ranks y = [1, 2.5, 2.5, 4], ranks p = [1, 2, 3, 4] -> r = 3/sqrt(10).
        y = np.array([1.0, 2.0, 2.0, 3.0])
        p = np.array([1.0, 2.0, 3.0, 4.0])
        assert M.spearman(y, p) == pytest.approx(3.0 / math.sqrt(10.0))
        assert M.spearman(np.arange(4.0), np.arange(4.0)) == pytest.approx(1.0)
        assert M.spearman(np.arange(4.0), np.arange(4.0)[::-1]) == pytest.approx(-1.0)
        assert math.isnan(M.spearman(np.array([7.0, 7.0]), np.array([1.0, 2.0])))

    def test_balanced_mae_equal_group_weight(self):
        groups = CFG["macro_groups"]
        y = np.array([4.0] * 10 + [8.0] * 2)           # imbalanced groups on purpose
        p = np.array([5.0] * 10 + [9.0] * 2)
        bm, per = M.balanced_mae(y, p, groups)
        assert bm == pytest.approx((1.0 + 1.0) / 2)    # NOT the label-weighted 1.0
        assert per["acidic"]["n"] == 10 and per["middle"]["n"] == 2

    def test_balanced_mae_skips_but_reports_empty_groups(self):
        groups = CFG["macro_groups"]
        y = np.array([6.0, 7.0])                        # no acidic, no alkaline
        p = np.array([6.5, 8.0])
        bm, per = M.balanced_mae(y, p, groups)
        assert bm == pytest.approx(0.75)                # middle only, equal weight
        assert per["acidic"] == {"n": 0, "mae": None}
        assert per["alkaline"] == {"n": 0, "mae": None}
        m = compute_ph_regression_metrics(y, p, CFG)
        assert sorted(m["balanced_mae_empty_groups"]) == ["acidic", "alkaline"]

    def test_regression_metric_keys(self):
        m = compute_ph_regression_metrics(self.y, self.p, CFG)
        for k in ("mae", "rmse", "balanced_mae", "r2", "pearson", "spearman",
                  "n_samples", "balanced_mae_per_group", "balanced_mae_empty_groups"):
            assert k in m, k
        for gone in ("micro_top1", "micro_soft", "soft_top3", "top1_mae",
                     "acc_within_1ph_top1", "pairwise_accuracy_exp_balanced"):
            assert gone not in m, "ph_v0.5 removed " + gone


class TestRegressionScore:
    def test_perfect_predictions_score_100(self):
        m = {"mae": 0.0, "rmse": 0.0, "balanced_mae": 0.0}
        assert ph_regression_score(m, CFG["score"]["weights"], CFG["score"]["scale"],
                                   TAU) == 100.0

    def test_bounded_and_positive(self):
        w = CFG["score"]["weights"]
        for errs in [(0.1, 0.2, 0.15), (1.0, 1.3, 1.5), (10.0, 20.0, 15.0),
                     (100.0, 200.0, 150.0)]:
            s = ph_regression_score(dict(zip(("mae", "rmse", "balanced_mae"), errs)),
                                    w, 100.0, TAU)
            # Mathematically in (0, 100]; the 4-decimal reporting round can reach
            # exactly 0.0 only for absurd errors (exp(-100) and smaller).
            assert 0.0 <= s <= 100.0
            assert s > 0.0 or min(errs) >= 100.0

    def test_monotonically_worse_in_each_metric(self):
        w = CFG["score"]["weights"]
        base = {"mae": 0.8, "rmse": 1.1, "balanced_mae": 1.4}
        s0 = ph_regression_score(base, w, 100.0, TAU)
        for k in base:
            worse = dict(base, **{k: base[k] + 0.05})
            assert ph_regression_score(worse, w, 100.0, TAU) < s0, k

    def test_constant_predictions_cannot_reach_100(self):
        rng = np.random.default_rng(0)
        y = rng.uniform(4.0, 10.0, size=200)
        p = np.full_like(y, 7.5)
        m = compute_ph_regression_metrics(y, p, CFG)
        s = ph_regression_score(m, CFG["score"]["weights"], CFG["score"]["scale"], TAU)
        assert 0.0 < s < 60.0

    def test_missing_metric_is_undefined_not_dropped(self):
        w = CFG["score"]["weights"]
        assert math.isnan(ph_regression_score({"mae": 1.0, "rmse": 1.0}, w, 100.0, TAU))

    def test_negative_error_rejected(self):
        with pytest.raises(ValueError):
            ph_regression_score({"mae": -1.0, "rmse": 1.0, "balanced_mae": 1.0},
                                CFG["score"]["weights"], 100.0, TAU)

    def test_legacy_ph_v04_score_still_verifies_the_frozen_archive(self):
        # The ph_v0.4 blend is retained ONLY for re-verifying results/ph/v0.3.0; it
        # must keep its exact published semantics.
        m = {"micro_soft": 0.5, "paper_macro_soft": 0.5, "soft_top3": 0.5,
             "pairwise_accuracy_exp_balanced": 1.0}
        assert ph_openplastic_score(
            m, {"micro_soft": 0.40, "paper_macro_soft": 0.30, "soft_top3": 0.20,
                "pairwise_accuracy_exp_balanced": 0.10}) == 55.0


# ------------------------------------------------------------------------- validator
class TestPhValidator:
    def test_accepts_any_finite_real_number(self):
        for v in (7.0, 7, 7.25, -0.0, 13.999, np.float64(6.375), 14.0, 0.0):
            out = validate_ph_continuous_prediction(v, 0.0, 14.0)
            assert out == float(v) and isinstance(out, float)

    @pytest.mark.parametrize("pred", [
        [7.5],              # a sequence is not one value (no top-3 since ph_v0.5)
        (7.5,),             # tuples too
        "7.5",              # strings are not numbers
        True,               # bools are not pH values
        None,
        float("nan"),
        float("inf"),
        -0.5,               # outside the physical pH scale
        14.5,
    ])
    def test_rejects_invalid_predictions(self, pred):
        with pytest.raises(ValidationError):
            validate_ph_continuous_prediction(pred, 0.0, 14.0)

    def test_no_grid_no_rounding(self):
        # The ph_v0.4 grid points are gone from validation: any continuous value in
        # the physical scale is legal, and nothing is snapped.
        assert validate_ph_continuous_prediction(7.3333, 0.0, 14.0) == 7.3333
        assert validate_ph_continuous_prediction(7.0, 0.0, 14.0) == 7.0

    def test_error_messages_say_ph(self):
        with pytest.raises(ValidationError, match="pH"):
            validate_ph_continuous_prediction([7.5], 0.0, 14.0)
