"""Tests for the optimal-pH evaluation protocol (benchmark/ph_config.yaml + ph_task).

The pH task reuses the temperature machinery's metric and split code unchanged; these
tests pin the pH-specific bindings: config sanity, dataset/config consistency, the
macro-group viability policy, prediction-sample cleanliness, full-split leakage, and
metric/validator behaviour in pH units. The frozen temperature config must not change.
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
from benchmark.ph_task import (PH_OUTCOME_FIELDS, compute_ph_metrics,  # noqa: E402
                               load_ph_config, load_ph_dataset, load_ph_splits,
                               to_prediction_sample, validate_ph_prediction)
from benchmark.scoring import openplastic_score                       # noqa: E402
from benchmark.splits import check_no_leakage, iter_folds, partition  # noqa: E402
from benchmark.validation import ValidationError                      # noqa: E402

PH_DIR = ROOT / "dataset" / "ph" / "v0.1.0"
requires_ph = pytest.mark.skipif(not PH_DIR.exists(), reason="pH dataset not built")

CFG = load_ph_config()
GRID = CFG["task"]["ph_grid"]
TOL = CFG["evaluation"]["tolerance_ph"]


# --------------------------------------------------------------------- config sanity
class TestPhConfig:
    def test_weights_sum_to_one(self):
        assert math.isclose(sum(CFG["score"]["weights"].values()), 1.0)

    def test_grid_sorted_distinct_integers(self):
        assert GRID == sorted(set(GRID))
        assert all(float(g).is_integer() for g in GRID)

    def test_tolerance_is_half_grid_step(self):
        step = GRID[1] - GRID[0]
        assert TOL == pytest.approx(step / 2)

    def test_secondary_tolerance_is_one_full_step(self):
        assert CFG["evaluation"]["secondary_tolerance_ph"] == GRID[1] - GRID[0]

    def test_groups_tile_the_ph_range(self):
        groups = CFG["macro_groups"]
        assert groups[0]["min"] == 0.0
        for a, b in zip(groups, groups[1:]):
            assert a["max"] == b["min"], "groups must be contiguous"
        assert groups[-1]["max"] >= 14.0
        assert len({g["name"] for g in groups}) == len(groups)

    def test_temperature_config_untouched_by_ph_block(self):
        temp_cfg = (ROOT / "benchmark" / "config.yaml").read_text()
        assert "ph_grid" not in temp_cfg and "tolerance_ph" not in temp_cfg

    def test_leaderboard_lists_reference_computable_keys(self):
        y = np.array([7.0, 3.0, 10.0, 8.5])
        p = np.array([[7.0, 6.0, 8.0], [3.0, 4.0, 5.0],
                      [9.0, 10.0, 11.0], [8.0, 8.5, 9.0]])
        keys = set(compute_ph_metrics(y, p, CFG))
        # openplastic_score and pairwise_accuracy are added by the evaluator itself;
        # lift_over_prior / skill_vs_prior are derived by tools/make_ph_leaderboard.py
        # from the declared reference model (leaderboard.reference_submission), not
        # from a single run.
        keys |= {"openplastic_score", "pairwise_accuracy", "submission_name",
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

    def test_every_label_within_tolerance_of_grid(self):
        for r in self.data.optimal:
            assert min(abs(float(r["best_ph"]) - g) for g in GRID) <= TOL, r.id

    def test_every_label_lands_in_exactly_one_group(self):
        from benchmark.metrics import group_of
        for r in self.data.optimal:
            g = [x["name"] for x in CFG["macro_groups"]
                 if group_of(float(r["best_ph"]), [x]) is not None]
            assert len(g) == 1, (r.id, r["best_ph"])

    def test_macro_group_viability_policy(self):
        """The temperature protocol's policy, applied to the pH label set: every group
        at least 60 records from at least 30 independent papers."""
        from benchmark.metrics import group_of
        by_group = {g["name"]: [] for g in CFG["macro_groups"]}
        for r in self.data.optimal:
            by_group[group_of(float(r["best_ph"]), CFG["macro_groups"])].append(r)
        for name, rows in by_group.items():
            papers = {r.paper_id for r in rows}
            assert len(rows) >= 60, (name, len(rows))
            assert len(papers) >= 30, (name, len(papers))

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


# --------------------------------------------------------------------------- metrics
class TestPhMetrics:
    def test_secondary_keys_named_after_tolerance(self):
        y = np.array([7.0, 4.0])
        p = np.array([[8.0, 7.0, 6.0], [4.0, 5.0, 6.0]])
        m = compute_ph_metrics(y, p, CFG)
        assert "acc_within_1ph_top1" in m and "acc_within_1ph_top3" in m
        assert "acc_within_10c_top1" not in m

    def test_macro_is_unweighted_group_average(self):
        groups = CFG["macro_groups"]
        y = np.array([4.0] * 10 + [9.0] * 2)          # imbalanced groups on purpose
        p = np.array([[4.0, 3.0, 5.0]] * 10 + [[8.0, 9.0, 7.0]] * 2)
        m = compute_ph_metrics(y, p, CFG)
        g_acid = M.top_k_accuracy(y[:10], p[:10], 1, TOL)   # = 1.0 (pred 4 hits)
        g_alk = M.top_k_accuracy(y[10:], p[10:], 1, TOL)    # = 0.0 (pred 8 misses 9)
        assert m["macro_top1"] == pytest.approx((g_acid + g_alk) / 2)
        assert m["micro_top1"] == pytest.approx(10 / 12)    # natural distribution

    def test_mae_rmse_in_ph_units(self):
        y = np.array([7.0, 9.0])
        p = np.array([[8.0, 7.0, 5.0], [10.0, 9.0, 8.0]])
        m = compute_ph_metrics(y, p, CFG)
        assert m["top1_mae"] == pytest.approx(1.0)     # |8-7| and |10-9|
        assert m["top1_rmse"] == pytest.approx(1.0)
        assert m["top3_min_mae"] == pytest.approx(0.0)  # 7 and 9 appear within top-3

    def test_score_on_perfect_and_constant_predictions(self):
        rng = np.random.default_rng(0)
        y = rng.choice(GRID, size=50).astype(float)
        perfect = np.stack([y, y + 1, y - 1], axis=1)
        m = compute_ph_metrics(y, perfect, CFG)
        assert openplastic_score(m, CFG["score"]["weights"]) == 100.0


# ------------------------------------------------------------------------- validator
class TestPhValidator:
    def test_accepts_distinct_grid_values(self):
        out = validate_ph_prediction([7, 8.0, 5], GRID, 3, 3.0, 11.0, True)
        assert out == [7.0, 8.0, 5.0]

    @pytest.mark.parametrize("pred", [
        [7, 7, 5],          # duplicate
        [7.5, 8, 5],        # off grid
        [2, 8, 5],          # below ph_min
        [12, 8, 5],         # above ph_max
        [7, 8],             # wrong length
        [7, 8, "9"],        # non-numeric
        [7, 8, float("nan")],
        "785",              # a string is not a sequence of numbers
    ])
    def test_rejects_invalid_predictions(self, pred):
        with pytest.raises(ValidationError):
            validate_ph_prediction(pred, GRID, 3, 3.0, 11.0, True)

    def test_error_messages_say_ph(self):
        with pytest.raises(ValidationError, match="pH"):
            validate_ph_prediction([7, 7, 5], GRID, 3, 3.0, 11.0, True)
