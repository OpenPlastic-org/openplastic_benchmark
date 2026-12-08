"""Tests for the identity/sequence + polymer baselines and their run integration."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from scripts import baseline_models as B
from scripts import run as R
from src import tracking

ROOT = Path(__file__).resolve().parents[1]


def row(paper, enzyme_id=None, sequence=None, polymer="PET", **extra):
    payload = {"paper_id": paper, "id": f"{paper}:{enzyme_id or sequence or 'x'}",
               "polymer": polymer}
    if enzyme_id:
        payload["enzyme_id"] = enzyme_id
    if sequence:
        payload["enzyme_sequence"] = sequence
    payload.update(extra)
    return payload


# ------------------------------------------------------------------- model inputs
def test_identity_falls_back_to_confirmed_sequence_and_never_invents_one():
    assert B.enzyme_key({"enzyme_id": "var_00001"}) == "id:var_00001"
    key = B.enzyme_key({"enzyme_sequence": "MKTAA"})
    assert key == B.enzyme_key({"enzyme_sequence": "MKTAA"})
    assert key != B.enzyme_key({"enzyme_sequence": "MKTAV"})
    assert B.enzyme_key({}) is None
    assert B.enzyme_key({"enzyme_sequence": "   "}) is None
    # The most specific tier comes first and the global fallback last.
    assert list(B.tier_keys({"enzyme_id": "e", "polymer": "PET"})) == [
        "enzyme_polymer", "enzyme", "polymer", "global"]


def test_sample_view_hides_labels_provenance_and_paper_identity():
    raw = row("paper_1", enzyme_id="var_1", best_temperature=60.0)
    raw.update({"provenance": {"curve": [1, 2]}, "features": {"buffer": "Tris"},
                "doi": "10.1/x", "temperatures": [40, 50]})
    assert B.sample_view(raw) == {
        "enzyme_id": "var_1", "polymer": "PET"}


def test_records_without_a_sequence_stay_eligible():
    train = [row("p1", enzyme_id="var_1", polymer="PET", best_temperature=40.0),
             row("p2", enzyme_id="var_1", polymer="PET", best_temperature=50.0),
             row("p3", enzyme_id="var_2", polymer="PCL", best_temperature=30.0)]
    model = B.fit_temperature(train)
    # enzyme_id only (no sequence) resolves through the enzyme tier
    pred = B.predict_temperature(model, {"enzyme_id": "var_1", "polymer": "PBS"})
    assert pred[0] in (40.0, 50.0)
    # no enzyme identity at all resolves through polymer/global, not by imputing
    pred = B.predict_temperature(model, {"polymer": "PCL"})
    assert pred[0] == 30.0
    assert 3 == len(set(B.predict_temperature(model, {})))


def test_temperature_prediction_is_three_distinct_grid_values():
    train = [row(f"p{i}", enzyme_id=f"var_{i}", best_temperature=20.0 + i)
             for i in range(30)]
    model = B.fit_temperature(train)
    pred = B.predict_temperature(model, {"enzyme_id": "var_3", "polymer": "PET"})
    assert len(pred) == 3 and len(set(pred)) == 3
    assert all(p in B.TEMPERATURE_GRID for p in pred)
    assert pred == B.predict_temperature(model, {"enzyme_id": "var_3", "polymer": "PET"})


def test_ph_prediction_stays_on_the_physical_scale():
    model = B.fit_ph([row("p1", enzyme_id="v1", best_ph=6.5),
                      row("p2", enzyme_id="v2", best_ph=9.5)])
    assert 0.0 <= B.predict_ph(model, {"enzyme_id": "v1", "polymer": "PET"}) <= 14.0
    assert B.predict_ph(model, {"enzyme_id": "v1", "polymer": "PET"}) == pytest.approx(6.5)


def test_degradation_endpoints_are_modeled_separately():
    rows = []
    for endpoint, value in (("mass_loss_percent", 10.0),
                            ("depolymerization_percent", 55.0),
                            ("conversion_percent", 90.0)):
        rows.append(row("p1", enzyme_id="v1", endpoint=endpoint,
                        degradation_percent=value))
    model = B.fit_degradation(rows)
    sample = {"enzyme_id": "v1", "polymer": "PET"}
    preds = B.predict_degradation(model, sample)
    assert preds == pytest.approx({"mass_loss_percent": 10.0,
                                   "depolymerization_percent": 55.0,
                                   "conversion_percent": 90.0})
    assert B.predict_degradation(model, sample, "conversion_percent") == pytest.approx(90.0)
    # each endpoint table contains only its own records
    for endpoint, value in (("mass_loss_percent", 10.0),
                            ("depolymerization_percent", 55.0),
                            ("conversion_percent", 90.0)):
        cell = model["tables"][endpoint]["enzyme_polymer"]
        assert list(cell.values()) == [[value, 1]]
    with pytest.raises(ValueError):
        B.predict_degradation(model, sample, "not_an_endpoint")


# --------------------------------------------------------------------- artifacts
def test_model_roundtrip_and_manifest(tmp_path):
    model = B.fit_temperature([row("p1", enzyme_id="v1", best_temperature=40.0)])
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    B.save_model(model_dir / "final_model.json.gz", model)
    assert B.load_model(model_dir / "final_model.json.gz") == model
    manifest = B.write_manifest(model_dir, source="scripts/baseline_models.py")
    assert set(manifest["files"]) == {"final_model.json.gz"}
    assert manifest["files"]["final_model.json.gz"]["sha256"] == B.file_sha256(
        model_dir / "final_model.json.gz")


# ---------------------------------------------------------------- run integration
def test_partition_keeps_whole_papers_apart():
    rows = [row("p1"), row("p1"), row("p2"), row("p3")]
    train, test = R.partition(rows, {"p2"})
    assert {r["paper_id"] for r in test} == {"p2"}
    assert {r["paper_id"] for r in train} == {"p1", "p3"}


def test_temperature_evaluation_trains_predicts_and_scores(tmp_path):
    config = yaml.safe_load((ROOT / "configs" / "config.yaml").read_text())
    rows = []
    for paper in range(5):
        for j in range(4):
            rows.append(row(f"paper_{paper}", enzyme_id=f"var_{j}", polymer="PET",
                            best_temperature=30.0 + 10.0 * j))
    splits = {"repeats": [{"repeat": 0, "folds": [
        {"fold": 0, "test_papers": ["paper_0"]},
        {"fold": 1, "test_papers": ["paper_1"]},
        {"fold": 2, "test_papers": ["paper_2"]},
        {"fold": 3, "test_papers": ["paper_3"]},
        {"fold": 4, "test_papers": ["paper_4"]},
    ]}]}
    run_path = tmp_path / "run"
    run_path.mkdir()
    (run_path / "run.log").write_text("")
    metrics, predictions, fold_metrics, fold_models, final_model = R.evaluate_temperature(
        rows, splits, config, run_path)
    assert len(predictions) == len(rows)
    assert len(fold_models) == 5 and len(fold_metrics) == 5
    assert all(len(p["pred"]) == 3 for p in predictions)
    assert metrics["n_samples_per_repeat"] == len(rows)
    assert 0.0 <= metrics["openplastic_score"] <= 100.0
    assert final_model["n_train_records"] == len(rows)
    json.dumps(metrics, allow_nan=False)


# ------------------------------------------------------------- committed-run health
def test_committed_tracked_runs_validate_and_load(tmp_path):
    registry = json.loads((ROOT / "runs" / "registry.json").read_text())
    tracked = [e for e in registry["runs"] if not e.get("legacy")]
    assert tracked, "expected at least one tracked run"
    for entry in tracked:
        path = ROOT / entry["path"]
        tracking.validate_run_artifacts(path)
        manifest = json.loads((path / "model" / "manifest.json").read_text())
        if manifest.get("kind") == "source_snapshot":
            # Submission evaluations snapshot the model source; only the shared
            # baseline lookup also stores fitted tables that B.load_model can read.
            assert (path / "model" / "model.py").is_file()
        else:
            model = B.load_model(path / "model" / "final_model.json.gz")
            assert model["task"] == entry["task"]
        for name, info in manifest["files"].items():
            assert B.file_sha256(path / "model" / name) == info["sha256"]
