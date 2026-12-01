"""Tests for the benchmark machinery.

The leakage and metric tests are the ones that matter: a silent bug in either would
make every published number wrong in a way no one would notice.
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
from benchmark.dataset import (OUTCOME_FIELDS, Record, load_dataset,   # noqa: E402
                               to_prediction_sample)
from benchmark.scoring import load_config, openplastic_score, rank_entries  # noqa: E402
from benchmark.splits import (assign_folds, build_splits, check_no_leakage,  # noqa: E402
                              iter_folds, load_splits, partition)
from benchmark.validation import ValidationError, validate_prediction  # noqa: E402

CONFIG = load_config()
GROUPS = CONFIG["macro_groups"]
GRID = CONFIG["task"]["temperature_grid"]


# --------------------------------------------------------------- dataset loading

def test_dataset_loads_and_is_well_formed():
    d = load_dataset("v1.0", ROOT)
    assert len(d.optimal) > 0 and len(d.pairs) > 0
    for r in d.optimal[:50]:
        assert isinstance(r["best_temperature"], (int, float))
        assert r.paper_id.startswith("paper_")
    for r in d.pairs[:50]:
        assert r["preferred"] in (1, 2)
        assert r["temperature_1"] != r["temperature_2"]


def test_missing_values_are_null_never_zero():
    """A feature absent from the source must be null, so models can tell them apart."""
    d = load_dataset("v1.0", ROOT)
    schema = d.schema["input_features"]
    sparse = [k for k, v in schema.items() if v["completeness_optimal"] < 0.9]
    assert sparse, "expected at least one incomplete feature in v1.0"
    seen_null = any(r.features.get(k) is None for k in sparse for r in d.optimal)
    assert seen_null


def test_prediction_sample_carries_no_label():
    d = load_dataset("v1.0", ROOT)
    for r in d.optimal[:200]:
        s = to_prediction_sample(r)
        assert not set(s) & OUTCOME_FIELDS
        assert "paper_id" not in s and "id" not in s
        assert "features" in s and "polymer" in s


# ------------------------------------------------------------------- splitting

def test_fold_assignment_is_deterministic_and_order_independent():
    papers = [f"paper_{i:03d}" for i in range(50)]
    a = assign_folds(papers, 5, seed=0)
    b = assign_folds(list(reversed(papers)), 5, seed=0)
    assert a == b
    assert assign_folds(papers, 5, seed=1) != a


def test_every_paper_tested_exactly_once_per_repeat():
    papers = {f"paper_{i:03d}" for i in range(40)}
    splits = build_splits(papers, n_repeats=2, n_folds=5)
    for rep in splits["repeats"]:
        seen = [p for f in rep["folds"] for p in f["test_papers"]]
        assert sorted(seen) == sorted(papers)
        assert len(seen) == len(set(seen))


def test_joint_split_prevents_cross_dataset_leakage():
    """The core guarantee: a test paper appears in neither training dataset."""
    d = load_dataset("v1.0", ROOT)
    splits = load_splits("v1.0", "cross_paper", ROOT)
    for repeat, fold, test_papers in iter_folds(splits):
        tr_opt, te_opt = partition(d.optimal, test_papers)
        tr_pair, _ = partition(d.pairs, test_papers)
        check_no_leakage(tr_opt, tr_pair, te_opt)


def test_check_no_leakage_actually_fires():
    """A guard that never fails is not a guard."""
    rec = Record({"id": "x", "paper_id": "paper_0001", "best_temperature": 50.0})
    with pytest.raises(AssertionError):
        check_no_leakage([rec], [], [rec])


def test_papers_really_do_overlap_the_two_datasets():
    """If this ever became false, joint splitting would be unnecessary."""
    d = load_dataset("v1.0", ROOT)
    both = {r.paper_id for r in d.optimal} & {r.paper_id for r in d.pairs}
    assert len(both) > 50


# --------------------------------------------------------------------- metrics

def test_top_k_accuracy_counts_any_of_the_first_k():
    y = np.array([50.0, 50.0, 50.0])
    p = np.array([[50.0, 60.0, 70.0],      # first is right
                  [60.0, 50.0, 70.0],      # second is right
                  [60.0, 70.0, 80.0]])     # none right
    assert M.top_k_accuracy(y, p, 1, 5.0) == pytest.approx(1 / 3)
    assert M.top_k_accuracy(y, p, 2, 5.0) == pytest.approx(2 / 3)
    assert M.top_k_accuracy(y, p, 3, 5.0) == pytest.approx(2 / 3)


def test_tolerance_boundary_is_inclusive():
    y = np.array([55.0])
    assert M.top_k_accuracy(y, np.array([[50.0, 60, 70]]), 1, 5.0) == 1.0
    assert M.top_k_accuracy(y, np.array([[49.9, 60, 70]]), 1, 5.0) == 0.0


def test_macro_averages_groups_equally_not_samples():
    # Nine 'moderate' samples all right, one 'low' sample wrong. Micro is high,
    # macro must be far lower, which is the whole point of reporting both.
    y = np.array([40.0] * 9 + [20.0])
    p = np.array([[40.0, 50, 60]] * 9 + [[80.0, 70, 60]])
    micro = M.top_k_accuracy(y, p, 1, 5.0)
    macro, per_group = M.macro_top_k_accuracy(y, p, 1, 5.0, GROUPS)
    assert micro == pytest.approx(0.9)
    assert macro == pytest.approx(0.5)
    assert per_group == {"low": 0.0, "moderate": 1.0}


def test_empty_macro_group_is_skipped_not_scored_zero():
    y = np.array([40.0, 45.0])
    p = np.array([[40.0, 50, 60], [50.0, 40, 60]])
    macro, per_group = M.macro_top_k_accuracy(y, p, 1, 5.0, GROUPS)
    assert set(per_group) == {"moderate"}
    assert macro == pytest.approx(1.0)


def test_group_boundaries_are_lower_exclusive_upper_inclusive():
    assert M.group_of(30.0, GROUPS) == "low"
    assert M.group_of(30.1, GROUPS) == "moderate"
    assert M.group_of(50.0, GROUPS) == "moderate"
    assert M.group_of(70.0, GROUPS) == "high"
    assert M.group_of(70.1, GROUPS) == "very_high"


def test_mae_rmse_and_min_mae():
    y = np.array([50.0, 50.0])
    p = np.array([[60.0, 50.0, 20.0], [40.0, 90.0, 50.0]])
    assert M.top1_mae(y, p) == pytest.approx(10.0)
    assert M.top1_rmse(y, p) == pytest.approx(10.0)
    assert M.top_k_min_mae(y, p, 2) == pytest.approx(5.0)   # (0 + 10) / 2
    assert M.top_k_min_mae(y, p, 3) == pytest.approx(0.0)


def test_min_mae_is_monotone_non_increasing_in_k():
    rng = np.random.default_rng(0)
    y = rng.uniform(20, 90, 200)
    p = rng.choice(GRID, size=(200, 3)).astype(float)
    m = [M.top_k_min_mae(y, p, k) for k in (1, 2, 3)]
    assert m[0] >= m[1] >= m[2]


# --------------------------------------------------------------------- scoring

def test_score_matches_the_published_formula():
    m = {"micro_top1": 0.4, "micro_top2": 0.6, "micro_top3": 0.8,
         "macro_top1": 0.3, "macro_top2": 0.5, "macro_top3": 0.7}
    expected = 100 * (.30 * .4 + .15 * .6 + .15 * .8 + .20 * .3 + .10 * .5 + .10 * .7)
    assert openplastic_score(m, CONFIG["score"]["weights"]) == pytest.approx(expected)


def test_score_bounds():
    w = CONFIG["score"]["weights"]
    assert openplastic_score({k: 0.0 for k in w}, w) == pytest.approx(0.0)
    assert openplastic_score({k: 1.0 for k in w}, w) == pytest.approx(100.0)
    assert abs(sum(w.values()) - 1.0) < 1e-9


def test_score_is_undefined_when_a_component_is_missing():
    """A model must not profit from failing to produce a metric."""
    w = CONFIG["score"]["weights"]
    assert math.isnan(openplastic_score({"micro_top1": 0.5}, w))
    assert math.isnan(openplastic_score({**{k: 0.5 for k in w},
                                         "macro_top3": float("nan")}, w))


def test_score_rejects_values_outside_zero_one():
    with pytest.raises(ValueError):
        openplastic_score({**{k: 0.5 for k in CONFIG["score"]["weights"]},
                           "micro_top1": 50.0}, CONFIG["score"]["weights"])


# ----------------------------------------------------------------- leaderboard

def test_ranking_is_deterministic_and_respects_direction():
    entries = [
        {"submission_name": "b", "openplastic_score": 50.0, "micro_top1": .4,
         "macro_top1": .3, "top1_mae": 9.0},
        {"submission_name": "a", "openplastic_score": 70.0, "micro_top1": .5,
         "macro_top1": .4, "top1_mae": 8.0},
    ]
    by_score = rank_entries(entries, "openplastic_score", CONFIG)
    assert [e["submission_name"] for e in by_score] == ["a", "b"]
    by_mae = rank_entries(entries, "top1_mae", CONFIG)          # ascending
    assert [e["submission_name"] for e in by_mae] == ["a", "b"]
    assert rank_entries(list(reversed(entries)), "openplastic_score", CONFIG) == by_score


def test_ties_break_deterministically_by_name():
    tied = [{"submission_name": n, "openplastic_score": 50.0, "micro_top1": .4,
             "macro_top1": .3, "top1_mae": 9.0} for n in ("zeta", "alpha")]
    assert [e["submission_name"] for e in
            rank_entries(tied, "openplastic_score", CONFIG)] == ["alpha", "zeta"]


# ------------------------------------------------------------------ validation

def test_prediction_validation_accepts_a_good_answer():
    assert validate_prediction([60, 70, 50], GRID, 3, 20, 90, True) == [60.0, 70.0, 50.0]


@pytest.mark.parametrize("bad", [
    [60, 70],                 # too few
    [60, 70, 50, 40],         # too many
    [60, 60, 50],             # duplicates
    [60, 70, 55],             # off grid
    [60, 70, 150],            # out of range
    [60, 70, "50"],           # not numeric
    [60, 70, float("nan")],   # not finite
    "607050",                 # not a sequence of numbers
])
def test_prediction_validation_rejects_bad_answers(bad):
    with pytest.raises(ValidationError):
        validate_prediction(bad, GRID, 3, 20, 90, True)


# -------------------------------------------------------- published artefacts

@pytest.mark.parametrize("version", ["v1.0", "v1.0.1", "v1.0.1-prepazy"])
def test_published_results_are_consistent_with_their_metrics(version):
    """Guards against a leaderboard that drifts from the result files behind it."""
    lb_path = ROOT / "results" / version / "leaderboard.json"
    if not lb_path.exists():
        pytest.skip("no leaderboard published yet")
    lb = json.loads(lb_path.read_text())
    w = CONFIG["score"]["weights"]
    for entry in lb["overall"]:
        detail = json.loads((ROOT / "results" / version / "models" /
                             f"{entry['submission_id']}.json").read_text())
        m = detail["metrics"]
        assert entry["openplastic_score"] == pytest.approx(m["openplastic_score"])
        assert m["openplastic_score"] == pytest.approx(openplastic_score(m, w), abs=1e-3)
    scores = [e["openplastic_score"] for e in lb["overall"]]
    assert scores == sorted(scores, reverse=True)


@pytest.mark.parametrize("version", ["v1.0", "v1.0.1", "v1.0.1-prepazy"])
def test_every_published_model_ran_the_full_protocol(version):
    lb_path = ROOT / "results" / version / "leaderboard.json"
    if not lb_path.exists():
        pytest.skip("no leaderboard published yet")
    expected = CONFIG["evaluation"]["n_repeats"] * CONFIG["evaluation"]["n_folds"]
    for entry in json.loads(lb_path.read_text())["overall"]:
        detail = json.loads((ROOT / "results" / version / "models" /
                             f"{entry['submission_id']}.json").read_text())
        assert detail["evaluation"]["evaluations_run"] == expected
