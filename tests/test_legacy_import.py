"""Integrity checks for the Step 1 historical import and development version."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "runs" / "registry.json"
LATEST = ROOT / "runs" / "latest.json"


def test_registry_and_latest_exist_and_are_consistent():
    registry = json.loads(REGISTRY.read_text())
    latest = json.loads(LATEST.read_text())
    runs = registry["runs"]
    assert runs and len({r["run_id"] for r in runs}) == len(runs)
    assert all(r["status"] in {"completed", "failed", "running"} for r in runs)
    assert latest["counts"]["legacy_completed"] == sum(1 for r in runs if r.get("legacy"))
    assert set(latest["latest"]) == {"temperature", "ph", "degradation"}
    completed_ids = {r["run_id"] for r in runs if r["status"] == "completed"}
    assert all(e["run_id"] in completed_ids for e in latest["latest"].values())
    assert set(latest["legacy_latest"]) == {"temperature", "ph", "degradation"}
    assert all(e["legacy"] for e in latest["legacy_latest"].values())


def test_every_legacy_entry_preserves_its_source_result():
    registry = json.loads(REGISTRY.read_text())
    legacy = [r for r in registry["runs"] if r.get("legacy")]
    assert len(legacy) == 51
    for entry in legacy:
        meta_path = ROOT / entry["path"] / "metadata.json"
        assert meta_path.is_file(), entry["run_id"]
        meta = json.loads(meta_path.read_text())
        assert meta["legacy"] is True and meta["status"] == "completed"
        source = ROOT / meta["source_result"]
        assert source.is_file(), meta["source_result"]
        assert hashlib.sha256(source.read_bytes()).hexdigest() == meta["source_result_sha256"]
        assert meta["model_artifact"]["available"] is False
        assert meta["config"]["available"] is False


def test_development_version_is_v0_0_1():
    assert (ROOT / "VERSION").read_text().strip() == "v0.0.1"
    changelog = (ROOT / "CHANGELOG.md").read_text()
    assert "## v0.0.1" in changelog
