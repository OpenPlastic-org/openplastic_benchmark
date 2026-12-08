"""The Data 2.0 weighted degradation summary is derived from endpoint scores only."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

from scripts.make_biodegradation_leaderboard import (
    WEIGHTED_SCORE_WEIGHTS,
    build_weighted_score,
)

ROOT = Path(__file__).resolve().parents[1]
CURRENT = ROOT / "results/biodegradation/v0.0.11"
ENDPOINTS = ("mass_loss_percent", "depolymerization_percent", "conversion_percent")


def test_weighted_score_matches_declared_45_45_10_formula():
    board = json.loads((CURRENT / "leaderboard.json").read_text())
    weighted = board["weighted_score"]
    assert weighted["weights"] == {
        "mass_loss_percent": 0.45,
        "depolymerization_percent": 0.45,
        "conversion_percent": 0.10,
    }
    assert weighted["formula"] == (
        "0.45 * mass_loss_score + 0.45 * depolymerization_score "
        "+ 0.10 * conversion_score")
    assert weighted["conversion_coverage"]["n_papers"] == 6
    assert weighted["conversion_coverage"]["exploratory"] is True

    rows = weighted["models"]
    assert [row["rank"] for row in rows] == [1, 2, 3]
    assert [row["submission_id"] for row in rows] == [
        "identity_polymer_baseline",
        "biodegradation_seqpoly",
        "biodegradation_baseline_polymer_only",
    ]
    for row in rows:
        assert set(row["endpoints"]) == set(ENDPOINTS)
        expected = sum(WEIGHTED_SCORE_WEIGHTS[endpoint]
                       * row["endpoints"][endpoint]["score"]
                       for endpoint in ENDPOINTS)
        assert math.isclose(row["score"], expected, rel_tol=0, abs_tol=1e-12)
        for endpoint in ENDPOINTS:
            metrics = row["endpoints"][endpoint]
            assert {"score", "mae", "rmse", "r2", "paper_macro_mae",
                    "n_records", "n_papers", "exploratory"} <= set(metrics)
            assert metrics["score"] == 100 - metrics["mae"]


def test_endpoint_metrics_remain_separate_and_published():
    board = json.loads((CURRENT / "leaderboard.json").read_text())
    assert set(board["endpoints"]) == set(ENDPOINTS)
    for endpoint in ENDPOINTS:
        rows = board["endpoints"][endpoint]
        assert len(rows) == 3
        assert {row["submission_id"] for row in rows} == {
            row["submission_id"] for row in board["weighted_score"]["models"]}
        for row in rows:
            assert {"mae", "rmse", "r2", "score", "paper_macro_mae"} <= set(row)


def test_weighted_csv_lists_the_same_models_and_components():
    with (CURRENT / "weighted_leaderboard.csv").open(newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    assert len(rows) == 3
    assert [int(row["rank"]) for row in rows] == [1, 2, 3]
    assert {"formula", "mass_loss_percent_weight",
            "depolymerization_percent_weight", "conversion_percent_weight",
            "conversion_n_papers", "conversion_largest_paper_fraction",
            "conversion_empty_folds", "conversion_exploratory"} <= set(reader.fieldnames)
    for row in rows:
        assert row["formula"] == (
            "0.45 * mass_loss_score + 0.45 * depolymerization_score "
            "+ 0.10 * conversion_score")
        assert float(row["mass_loss_percent_weight"]) == 0.45
        assert float(row["depolymerization_percent_weight"]) == 0.45
        assert float(row["conversion_percent_weight"]) == 0.10
        assert int(row["conversion_n_papers"]) == 6
        assert row["conversion_exploratory"] == "True"
        expected = sum(WEIGHTED_SCORE_WEIGHTS[endpoint]
                       * float(row[f"{endpoint}_score"])
                       for endpoint in ENDPOINTS)
        assert math.isclose(float(row["weighted_score"]), expected,
                            rel_tol=0, abs_tol=1e-6)


def test_historical_degradation_board_keeps_endpoint_only_schema():
    archived = json.loads(
        (ROOT / "results/biodegradation/v0.1.0/leaderboard.json").read_text())
    assert "weighted_score" not in archived
    assert build_weighted_score({}, "v0.1.0") is None
