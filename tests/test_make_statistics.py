"""Statistics loader: historical dataset directories and the unified master views."""
from __future__ import annotations

from scripts.make_statistics import load_temperature_source


def test_historical_source_uses_data_dataset_directory():
    version, opt, prs, metadata, splits = load_temperature_source("v1.0", None)
    assert version == "v1.0"
    assert len(opt) == 899
    assert len(prs) == 12427
    assert metadata["dataset_version"] == "v1.0"
    assert splits["n_papers"] == 387


def test_master_source_uses_views_and_shared_split():
    version, opt, prs, metadata, splits = load_temperature_source(
        "v0.0.1", "data/master/v0.0.1")
    assert version == "v0.0.1"
    assert len(opt) == 925
    assert len(prs) == 12803
    assert metadata["namespace"] == "master"
    assert splits["n_papers"] == 554
    assert splits["n_repeats"] * splits["n_folds"] == 15
