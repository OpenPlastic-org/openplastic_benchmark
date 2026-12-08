"""Unified v0.0.1 optimal-pH evaluation: buffer-free inputs, shared folds, no leakage."""
from __future__ import annotations

from pathlib import Path

import pytest

from benchmark.dataset import Record
from benchmark.ph_task import (PH_OUTCOME_FIELDS, model_input_view,
                               to_prediction_sample)
from scripts import evaluate_unified_ph as E
from scripts.run import load_splits

ROOT = Path(__file__).resolve().parents[1]


def test_master_ph_rows_keep_polymer_and_sequence_and_hide_outcomes():
    rows = E.load_optimal()
    assert len(rows) == 1983
    assert len({row["paper_id"] for row in rows}) == 265
    assert sum(1 for row in rows if row.get("polymer")) == 1980
    assert sum(1 for row in rows if row.get("enzyme_sequence")) == 1748
    for row in rows:
        sample = to_prediction_sample(Record(row))
        assert "polymer" in sample
        assert "provenance" not in sample
        assert not set(sample) & PH_OUTCOME_FIELDS
        assert "paper_id" not in sample and "id" not in sample
        # The source view intentionally stores buffer, but the model view must drop it.
        assert "buffer" not in sample.get("features", {})
        assert "best_ph" not in sample.get("features", {})
        assert "tested_ph_values" not in sample.get("features", {})


def test_coverage_audit_reports_polymer_sequence_and_buffer_separation():
    rows = E.load_optimal()
    schema = __import__("json").loads(E.SCHEMA_PATH.read_text())
    audit = E.coverage_audit(rows, schema)
    assert audit["polymer_present"] == 1980
    assert audit["polymer_missing"] == 3
    assert audit["sequence_present"] == 1748
    assert audit["buffer_forbidden"] is True
    assert audit["buffer_present_in_source"] == 1983
    assert audit["protected_feature_keys_present"] == []


def test_measured_curves_cover_every_scoreable_label_source():
    rows = E.load_optimal()
    optimal = [Record(row) for row in rows]
    from benchmark.dataset import Dataset
    data = Dataset(version="v0.0.1", optimal=optimal)
    curves = E.build_ph_curves(data)
    b = [r for r in rows if r["label_source"] == "B_plasticdb_series"]
    c = [r for r in rows if r["label_source"] == "C_pazy_series"]
    assert all(r["id"] in curves for r in b)
    assert all(r["id"] in curves for r in c)
    # A_reported rows have no measured curve and are never scored.
    assert all(r["id"] not in curves for r in rows
               if r["label_source"] == "A_reported")


def test_shared_split_is_paper_disjoint_and_covers_every_ph_paper():
    rows = E.load_optimal()
    splits = load_splits()
    ph_papers = {row["paper_id"] for row in rows}
    split_papers = set()
    for repeat in splits["repeats"]:
        for fold in repeat["folds"]:
            split_papers.update(fold["test_papers"])
    assert ph_papers <= split_papers
    assert E.fold_signature(rows, splits) == E.fold_signature(rows, splits)
    for _, _, test_papers in E.iter_folds(splits):
        train = [row for row in rows if row["paper_id"] not in test_papers]
        test = [row for row in rows if row["paper_id"] in test_papers]
        assert not {row["paper_id"] for row in train} & test_papers
        assert {row["paper_id"] for row in test} <= test_papers


def test_polymer_prior_smoke_runs_one_shared_fold():
    result = E.evaluate_ph_model(
        ROOT / "src" / "models" / "ph_baseline_prior",
        limit_folds=1, verbose=False)
    assert result["evaluation"]["status"] == "partial"
    assert result["evaluation"]["evaluations_run"] == 1
    assert result["evaluation"]["expected_evaluations"] == 15
    assert result["evaluation"]["dataset_version"] == "v0.0.1"
    assert result["evaluation"]["protocol_version"] == "ph_v0.5"
    assert result["evaluation"]["test_ids_sha256"]
    assert result["predictions"]
    for row in result["predictions"]:
        assert 0.0 <= row["pred"] <= 14.0
    metrics = result["metrics"]
    for key in ("openplastic_score", "mae", "rmse", "r2",
                "macro_retention", "micro_retention", "n_scored", "n_unscored"):
        assert key in metrics
    assert metrics["openplastic_score"] > 0
    assert result["evaluation"]["leakage_checks"]["buffer_absent_from_inputs"]


def test_identity_adapter_dispatches_to_the_ph_lookup():
    from src.models.identity_polymer_baseline import model as adapter
    train = [
        {"paper_id": "p1", "id": "1", "enzyme_id": "e1", "polymer": "PET",
         "best_ph": 8.0},
        {"paper_id": "p2", "id": "2", "enzyme_id": "e1", "polymer": "PET",
         "best_ph": 9.0},
    ]
    fitted = adapter.train(train, [])
    assert fitted["task"] == "ph"
    pred = adapter.predict(fitted, {"enzyme_id": "e1", "polymer": "PET",
                                    "best_ph": 2.0, "paper_id": "secret"})
    assert isinstance(pred, float)
    assert 8.0 <= pred <= 9.0


def test_existing_pH_result_is_not_overwritten_without_opt_in(tmp_path):
    out = tmp_path / "ph_baseline_prior.json"
    out.write_text("{}")
    with pytest.raises(SystemExit):
        E.run_one("ph_baseline_prior", None, out, verbose=False, overwrite=False)
