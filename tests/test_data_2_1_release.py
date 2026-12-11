"""Read-only checks for the Data 2.1 release-asset manifest."""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RELEASE = json.loads((ROOT / "data" / "master" / "v0.1.0.release.json").read_text())
METADATA = json.loads((ROOT / "data" / "master" / "v0.1.0" / "metadata.json").read_text())


def test_release_manifest_matches_dataset_metadata():
    assert RELEASE["dataset_version"] == METADATA["dataset_version"] == "v0.1.0"
    assert RELEASE["dataset_label"] == METADATA["dataset_label"] == "Data 2.1"
    assert RELEASE["asset"].startswith("data-2.1-")
    assert RELEASE["asset"].endswith(".tar.gz")


def test_release_asset_url_and_checksum():
    tag, asset = RELEASE["release_tag"], RELEASE["asset"]
    assert tag == "data-2.1"
    assert RELEASE["url"] == (
        "https://github.com/OpenPlastic-org/openplastic_benchmark"
        f"/releases/download/{tag}/{asset}"
    )
    assert re.fullmatch(r"[0-9a-f]{64}", RELEASE["sha256"])
    assert isinstance(RELEASE["size_bytes"], int) and RELEASE["size_bytes"] > 0


def test_required_files_are_the_ignored_payload():
    required = set(RELEASE["required_files"])
    assert required <= set(METADATA["files"])
    for name in (
        "database/labels.jsonl",
        "database/evidence.jsonl",
        "views/temperature/temperature_pairs.jsonl",
        "views/ph/ph_pairs.jsonl",
        "views/degradation/measurements.jsonl",
    ):
        assert name in required
    assert not any(name.endswith(".json") for name in required)


def test_fetch_script_is_shipped():
    assert (ROOT / "scripts" / "fetch_data_2_1.py").is_file()
