"""Unified v0.0.1 evaluation: polymer inputs, shared test samples and no leakage."""
from __future__ import annotations

from pathlib import Path

import pytest

from benchmark.dataset import OUTCOME_FIELDS, Record, to_prediction_sample
from scripts import evaluate_unified as E
from scripts.run import load_splits

ROOT = Path(__file__).resolve().parents[1]


def test_master_temperature_rows_keep_polymer_and_hide_outcomes():
    rows = E.load_rows("temperature")
    assert len(rows) == 925
    assert sum(1 for row in rows if row.get("polymer")) == 921
    for row in rows:
        sample = to_prediction_sample(Record(row))
        assert "polymer" in sample
        assert not set(sample) & OUTCOME_FIELDS
        assert "paper_id" not in sample and "id" not in sample
        assert "best_temperature" not in sample.get("features", {})
        assert "tested_temperatures" not in sample.get("features", {})
    # 26 records have no collapsed plastic feature but still have a top-level polymer;
    # the raw polymer is the legitimate identity input and is never imputed.
    assert sum(1 for row in rows
               if row.get("polymer") and row.get("features", {}).get("plastic") is None) == 26


def test_shared_split_is_paper_disjoint_and_has_a_stable_signature():
    rows = E.load_rows("temperature")
    splits = load_splits()
    assert E.fold_signature(rows, splits) == E.fold_signature(rows, splits)
    for _, _, test_papers in E.iter_folds(splits):
        train, test = E.partition(rows, test_papers)
        assert not {row["paper_id"] for row in train} & test_papers
        assert {row["paper_id"] for row in test} <= test_papers


def test_polymer_prior_smoke_runs_one_shared_fold():
    result = E.evaluate_temperature_model(
        ROOT / "src" / "models" / "baseline_plastic_only",
        limit_folds=1, verbose=False)
    assert result["evaluation"]["status"] == "partial"
    assert result["evaluation"]["evaluations_run"] == 1
    assert result["evaluation"]["expected_evaluations"] == 15
    assert result["evaluation"]["dataset_version"] == "v0.0.1"
    assert result["evaluation"]["test_ids_sha256"]
    assert result["predictions"]
    for row in result["predictions"]:
        assert len(row["pred"]) == 3
        assert len(set(row["pred"])) == 3
        assert all(20.0 <= value <= 90.0 for value in row["pred"])
    assert result["metrics"]["openplastic_score"] > 0


def test_identity_adapter_uses_the_shared_lookup():
    from src.models.identity_polymer_baseline import model as adapter
    train = [
        {"paper_id": "p1", "id": "1", "enzyme_id": "e1", "polymer": "PET",
         "best_temperature": 40.0},
        {"paper_id": "p2", "id": "2", "enzyme_id": "e1", "polymer": "PET",
         "best_temperature": 50.0},
    ]
    fitted = adapter.train(train, [])
    pred = adapter.predict(fitted, {"enzyme_id": "e1", "polymer": "PET",
                                    "best_temperature": 90.0,
                                    "paper_id": "secret"})
    assert len(pred) == 3 and len(set(pred)) == 3
    assert pred[0] in (40.0, 50.0)


def test_existing_result_is_not_overwritten_without_opt_in(tmp_path):
    out = tmp_path / "baseline_plastic_only.json"
    out.write_text("{}")
    with pytest.raises(SystemExit):
        E.run_one("baseline_plastic_only", None, out, track=False,
                  verbose=False, overwrite=False)
