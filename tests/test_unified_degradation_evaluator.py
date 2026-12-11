"""Unified Data 2.0 degradation evaluation: one endpoint-aware model, one index."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmark.biodegradation import endpoint_weights, weighted_index
from scripts import evaluate_unified_degradation as E
from scripts.run import load_splits, read_jsonl

ROOT = Path(__file__).resolve().parents[1]


def test_master_degradation_rows_cover_three_endpoints_and_hide_outcomes():
    rows = list(read_jsonl(E.VIEW_PATH))
    assert len(rows) == 5243
    assert len({row["paper_id"] for row in rows}) == 241
    counts = {endpoint: sum(row["endpoint"] == endpoint for row in rows)
              for endpoint in {row["endpoint"] for row in rows}}
    assert counts == {"mass_loss_percent": 2151,
                      "depolymerization_percent": 1782,
                      "conversion_percent": 1310}
    schema = json.loads(E.SCHEMA_PATH.read_text())
    audit = E.coverage_audit(rows, schema)
    assert audit["endpoint_absent_from_inputs"] is True
    assert audit["endpoint_preserved_for_training"] is True
    assert audit["n_records"] == 5243
    assert audit["n_papers"] == 241


def test_shared_split_is_paper_disjoint_and_covers_every_degradation_paper():
    rows = list(read_jsonl(E.VIEW_PATH))
    splits = load_splits()
    for _, _, test_papers in E.iter_folds(splits):
        train = [row for row in rows if row["paper_id"] not in test_papers]
        test = [row for row in rows if row["paper_id"] in test_papers]
        assert not {row["paper_id"] for row in train} & test_papers
        assert {row["paper_id"] for row in test} <= test_papers
    assert E.fold_signature(rows, splits) == E.fold_signature(
        rows, json.loads(json.dumps(splits)))
    changed = json.loads(json.dumps(splits))
    first, second = changed["repeats"][0]["folds"][:2]
    first["test_papers"], second["test_papers"] = (
        second["test_papers"], first["test_papers"])
    assert E.fold_signature(rows, changed) != E.fold_signature(rows, splits)


def test_polymer_prior_smoke_runs_one_endpoint_aware_model_per_fold():
    result = E.evaluate_degradation_model(
        ROOT / "src" / "models" / "biodegradation_baseline_polymer_only",
        limit_folds=1, verbose=False)
    ev = result["evaluation"]
    assert ev["status"] == "partial"
    assert ev["results_version"] == "v0.0.14"
    assert ev["dataset_version"] == "v0.0.1"
    assert ev["protocol_version"] == "biodegradation_v0.2"
    assert ev["evaluations_run"] == 1
    assert ev["expected_evaluations"] == 15
    assert ev["fold_coverage"]["expected_per_endpoint"] == {
        "mass_loss_percent": 15,
        "depolymerization_percent": 15,
        "conversion_percent": 11,
    }
    assert len(ev["fold_coverage"]["empty_folds"]["conversion_percent"]) == 4
    assert ev["prediction"]["endpoint_as_feature"] is False
    assert set(result["endpoints"]) == {
        "mass_loss_percent", "depolymerization_percent", "conversion_percent"}
    for endpoint, item in result["endpoints"].items():
        assert item["evaluations_run"] == 1
        assert item["predictions"]
        assert all(0.0 <= row["pred"] <= 100.0 for row in item["predictions"])
        assert item["metrics"]["score"] == pytest.approx(100 - item["metrics"]["mae"])
    assert result["metrics"]["combined_endpoint_scores"] is True
    weights = endpoint_weights()
    scores = {endpoint: item["metrics"]["score"]
              for endpoint, item in result["endpoints"].items()}
    expected_index = weighted_index(scores, weights)
    assert result["score"]["value"] == pytest.approx(expected_index)
    assert result["metrics"]["degradation_index"] == pytest.approx(expected_index)
    assert result["metrics"]["overall_score"] == pytest.approx(expected_index)
    assert result["metrics"]["weights"] == weights


def test_identity_adapter_dispatches_to_the_endpoint_aware_degradation_lookup():
    from src.models.identity_polymer_baseline import model as adapter
    train = [
        {"paper_id": "p1", "id": "1", "enzyme_id": "e1", "polymer": "PET",
         "endpoint": "mass_loss_percent", "degradation_percent": 20.0},
        {"paper_id": "p2", "id": "2", "enzyme_id": "e1", "polymer": "PET",
         "endpoint": "mass_loss_percent", "degradation_percent": 40.0},
    ]
    fitted = adapter.train(train, [])
    assert fitted["task"] == "degradation"
    pred = adapter.predict(fitted, {"enzyme_id": "e1", "polymer": "PET",
                                    "degradation_percent": 99.0,
                                    "endpoint": "mass_loss_percent"},
                           "mass_loss_percent")
    assert isinstance(pred, float)
    assert 20.0 <= pred <= 40.0


def test_existing_degradation_result_is_not_overwritten_without_opt_in(tmp_path):
    out = tmp_path / "biodegradation_seqpoly.json"
    out.write_text("{}")
    with pytest.raises(SystemExit):
        E.run_one("biodegradation_seqpoly", None, out, False, verbose=False,
                  overwrite=False)
