"""Minimal tests for immutable run tracking, registry and latest selection."""
from __future__ import annotations

import json

import pytest

from src import tracking


@pytest.fixture()
def store(tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    monkeypatch.setattr(tracking, "RUNS_DIR", runs)
    monkeypatch.setattr(tracking, "LEGACY_DIR", runs / "legacy")
    monkeypatch.setattr(tracking, "REGISTRY_PATH", runs / "registry.json")
    monkeypatch.setattr(tracking, "LATEST_PATH", runs / "latest.json")
    return runs


def model_dir(tmp_path):
    path = tmp_path / "model"
    path.mkdir()
    (path / "model.py").write_text("def train(*a): return {}\n")
    (path / "metadata.json").write_text(json.dumps({"name": "Fake"}))
    return path


def complete_run(store, tmp_path, run_id=None, score=50.0):
    source = model_dir(tmp_path)
    path = tracking.create_run("temperature", "fake", {"task": "temperature"},
                               model_source=source, run_id=run_id)
    (path / "run.log").write_text("trained\n")
    return tracking.finalize_run(
        path,
        result={"submission": {"name": "Fake"}},
        metrics={"openplastic_score": score},
        predictions=[{"id": "x", "y_true": 40.0, "pred": [40.0, 50.0, 60.0]}],
        fold_metrics=[{"repeat": 0, "openplastic_score": score}],
        model_source=source,
        dataset_version="v1.0.1",
        protocol_version="v1.0",
        results_version="v0.0.1",
    )


def test_run_id_is_timestamped_and_unique():
    ids = {tracking.new_run_id() for _ in range(5)}
    assert len(ids) == 5
    assert all(tracking.RUN_ID_RE.match(run_id) for run_id in ids)


def test_successful_run_writes_artifacts_and_updates_latest(store, tmp_path):
    entry = complete_run(store, tmp_path)
    path = tracking.run_dir("temperature", entry["run_id"])
    for name in tracking.REQUIRED_ARTIFACTS:
        assert (path / name).is_file(), name
    assert (path / "model" / "model.py").is_file()
    assert (path / "predictions.parquet").is_file()
    assert entry["status"] == "completed"
    latest = json.loads(tracking.LATEST_PATH.read_text())
    assert latest["latest"]["temperature"]["run_id"] == entry["run_id"]
    assert latest["best"]["temperature|v1.0.1|v1.0"]["run_id"] == entry["run_id"]


def test_failed_run_never_replaces_latest(store, tmp_path):
    good = complete_run(store, tmp_path, run_id="20261207T160000Z_00000001", score=40)
    bad = tracking.create_run("temperature", "fake", {"task": "temperature"},
                              run_id="20261207T170000Z_00000002")
    (bad / "run.log").write_text("crashed\n")
    tracking.fail_run(bad, "boom")
    latest = json.loads(tracking.LATEST_PATH.read_text())
    assert latest["latest"]["temperature"]["run_id"] == good["run_id"]
    assert latest["counts"]["failed"] == 1


def test_latest_and_best_keep_legacy_separate_from_tracked_runs(store):
    legacy = {"run_id": "legacy-t-v1-fake", "task": "temperature", "status": "completed",
              "legacy": True, "dataset_version": "v1.0", "protocol_version": "v1.0",
              "metrics": {"openplastic_score": 99.0}, "finished_utc": "2026-01-01T00:00:00Z"}
    tracked = {"run_id": "20261207T160000Z_00000003", "task": "temperature",
               "status": "completed", "legacy": False, "dataset_version": "v1.0",
               "protocol_version": "v1.0", "metrics": {"openplastic_score": 10.0},
               "finished_utc": "2026-12-07T16:00:00Z"}
    latest = tracking.select_latest([legacy, tracked])
    assert latest["temperature"]["run_id"] == tracked["run_id"]
    assert latest["temperature"]["legacy"] is False
    # Best compares only compatible task/dataset/protocol; a legacy score may still win.
    assert tracking.select_best([legacy, tracked])["temperature|v1.0|v1.0"]["run_id"] == legacy["run_id"]


def test_artifact_validation_rejects_incomplete_run(store, tmp_path):
    path = tracking.create_run("temperature", "fake", {"task": "temperature"})
    with pytest.raises(tracking.RunValidationError, match="missing artifacts"):
        tracking.validate_run_artifacts(path)
