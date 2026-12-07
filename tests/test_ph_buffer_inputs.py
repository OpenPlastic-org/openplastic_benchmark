"""The pH model boundary removes buffers without changing source evidence."""
from copy import deepcopy
import json
from pathlib import Path
import pytest
from benchmark.dataset import Record, to_prediction_sample as temperature_sample
from benchmark.ph_task import (model_input_view, training_view, to_prediction_sample,
                               load_ph_dataset, load_ph_feature_schema, build_ph_curves)


def test_buffer_payloads_and_aliases_are_removed_at_both_boundaries():
    raw = {"id": "x", "paper_id": "p", "enzyme_sequence": "ACD", "polymer": "PET",
           "best_ph": 8.5, "ph_1": 7.0, "ph_2": 8.5, "preferred": 2,
           "comparison_weight": 1.0, "buffer": "Tris pH 8.5 100 mM",
           "conditions": {"buffer_type": "Tris", "concentration": 100},
           "provenance": {"raw": "Tris pH 8.5 100 mM"},
           "features": {"buffer": "Tris pH 8.5 100 mM", "buffer_type": "Tris",
                        "buffer_concentration": 100, "concentration": 100,
                        "buffer_ph": 8.5, "ph_from_buffer": 8.5, "ph": 8.5,
                        "buffer_embedding_0": 9, "buffer_pka": 8.1,
                        "esm_pc0": 0.2, "tm_self": None, "plastic": "PET",
                        "assay_temperature_c": 40}}
    original = deepcopy(raw)
    train = training_view([Record(raw)])[0]
    pred = to_prediction_sample(Record(raw))
    for view in [train, pred]:
        assert view["features"] == {"esm_pc0": 0.2, "tm_self": None,
                                    "plastic": "PET", "assay_temperature_c": 40}
        assert not {"buffer", "conditions", "provenance"} & view.keys()
    assert train["best_ph"] == 8.5 and train["ph_1"] == 7.0
    assert train["ph_2"] == 8.5 and train["preferred"] == 2
    assert train["paper_id"] == "p" and train["comparison_weight"] == 1.0
    assert not {"best_ph", "ph_1", "ph_2", "paper_id"} & pred.keys()
    assert raw == original
    assert temperature_sample(Record(raw))["features"]["buffer"] == raw["buffer"]


def test_whole_dataset_model_views_are_buffer_free_and_labels_unchanged():
    data = load_ph_dataset()
    fields = load_ph_feature_schema()["input_features"]
    assert not any("buffer" in k.lower() for k in fields)
    assert "ph" not in fields and "phylum" in fields
    for records in [data.optimal, data.pairs]:
        for raw, clean in zip(records, training_view(records)):
            assert set(clean["features"]) <= set(fields)
            assert "buffer" not in clean["features"]
            for key in ["id", "paper_id", "best_ph", "ph_1", "ph_2", "preferred"]:
                if key in raw.raw:
                    assert clean[key] == raw[key]
            assert "buffer" in raw.features  # the stored data are untouched
    assert len(data.optimal) == 1983 and len(data.pairs) == 21443
    curves = build_ph_curves(data)
    assert len(curves) == 1514
    assert len({r.paper_id for r in data.optimal if r.id in curves}) == 95


def test_buffer_changes_do_not_change_model_inputs():
    a = {"features": {"buffer": "Tris 100mM pH8.5", "esm_pc0": 1.0},
         "best_ph": 8.0, "paper_id": "p"}
    b = deepcopy(a)
    b["features"].update(buffer="acetate 1M pH4", buffer_concentration=1000,
                         buffer_type="acetate", buffer_derived_ph=4)
    b["raw_buffer"] = "acetate pH4"
    assert model_input_view(a, True) == model_input_view(b, True)
    assert model_input_view(a) == model_input_view(b)


def test_verifier_rejects_results_without_current_input_schema(tmp_path):
    from benchmark.ph_task import load_ph_config, ph_input_schema_identity
    from scripts.verify_ph_results import verify_ph
    cfg = load_ph_config()
    archived = Path("results/ph/v0.4.0/models/ph_baseline_prior.json")
    result = json.loads(archived.read_text())
    path = tmp_path / "result.json"
    path.write_text(json.dumps(result))
    errors = verify_ph(path, cfg, cfg["protocol_version"], cfg["results_version"])
    assert any("input schema" in e for e in errors)
    result["evaluation"]["input_schema"] = ph_input_schema_identity()
    path.write_text(json.dumps(result))
    assert not verify_ph(path, cfg, cfg["protocol_version"], cfg["results_version"])
