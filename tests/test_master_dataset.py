"""Read-only checks for the unified master dataset v0.0.1."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MASTER = ROOT / "data" / "master" / "v0.0.1"


def jsonl(path: Path):
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def metadata() -> dict:
    return json.loads((MASTER / "metadata.json").read_text())


def test_master_version_and_actual_label_counts():
    meta = metadata()
    assert meta["dataset_version"] == "v0.0.1"
    assert meta["namespace"] == "master"
    assert meta["source_versions"] == {
        "temperature": "v0.0.1", "ph": "v0.2.0", "degradation": "v0.1.0",
    }
    counts = meta["counts"]["label_counts"]
    assert counts["temperature"]["record_types"] == {
        "temperature_optimum": 925, "temperature_pair": 12803,
    }
    assert counts["ph"]["record_types"] == {
        "ph_optimum": 1983, "ph_pair": 21443,
    }
    assert counts["degradation"]["endpoints"] == {
        "conversion_percent": 1310,
        "depolymerization_percent": 1782,
        "mass_loss_percent": 2151,
    }
    assert counts["degradation"]["records"] == 5243
    assert meta["counts"]["label_records"] == 42397
    assert meta["counts"]["evidence_records"] == 64224
    assert meta["counts"]["papers"] == 1148
    assert meta["counts"]["benchmark_papers"] == 554
    assert meta["counts"]["experiments"] == 5766
    assert (MASTER / "views/ph/model_feature_schema.json").read_bytes() == (
        ROOT / "configs/ph_feature_schema.json").read_bytes()

    views = meta["counts"]["view_records"]
    expected = {
        "views/temperature/optimal_temperature.jsonl": 925,
        "views/temperature/temperature_pairs.jsonl": 12803,
        "views/ph/optimal_ph.jsonl": 1983,
        "views/ph/ph_pairs.jsonl": 21443,
        "views/degradation/measurements.jsonl": 5243,
        "views/degradation/exclusions.jsonl": 7016,
    }
    assert {k: views[k] for k in expected} == expected
    for path, n in expected.items():
        assert sum(1 for _ in jsonl(MASTER / path)) == n


def test_views_preserve_source_records():
    pairs = [
        ("data/dataset/v0.0.1/optimal_temperature.jsonl",
         "views/temperature/optimal_temperature.jsonl"),
        ("data/dataset/v0.0.1/temperature_pairs.jsonl",
         "views/temperature/temperature_pairs.jsonl"),
        ("data/dataset/ph/v0.2.0/optimal_ph.jsonl", "views/ph/optimal_ph.jsonl"),
        ("data/dataset/ph/v0.2.0/ph_pairs.jsonl", "views/ph/ph_pairs.jsonl"),
    ]
    for source, view in pairs:
        src = list(jsonl(ROOT / source))
        out = list(jsonl(MASTER / view))
        assert src == out

    src = list(jsonl(ROOT / "data/dataset/biodegradation/v0.1.0/measurements.jsonl"))
    out = list(jsonl(MASTER / "views/degradation/measurements.jsonl"))
    assert len(src) == len(out) == 5243
    changed = 0
    for left, right in zip(src, out):
        assert left["paper_id"] != right["paper_id"] or "source_paper_id" not in right
        if left["paper_id"] != right["paper_id"]:
            changed += 1
            assert right["source_paper_id"] == left["paper_id"]
        assert {k: v for k, v in left.items() if k != "paper_id"} == {
            k: v for k, v in right.items() if k not in {"paper_id", "source_paper_id"}}
    assert changed > 0


def test_paper_table_and_shared_split_cover_every_view_paper():
    meta = metadata()
    papers = list(jsonl(MASTER / "database/papers.jsonl"))
    by_id = {p["paper_id"]: p for p in papers}
    assert len(by_id) == len(papers) == meta["counts"]["papers"]
    dois = [p["doi"] for p in papers if p["doi"]]
    assert len(dois) == len(set(dois))

    splits = json.loads((MASTER / "splits/cross_paper.json").read_text())
    benchmark = {p["paper_id"] for p in papers if p["is_benchmark_paper"]}
    assert splits["n_benchmark_papers"] == len(benchmark) == 554
    assert splits["n_master_papers"] == len(papers) == 1148
    assert len(splits["repeats"]) == 3
    for rep in splits["repeats"]:
        seen = [paper for fold in rep["folds"] for paper in fold["test_papers"]]
        assert len(seen) == len(set(seen))
        assert set(seen) == benchmark
        sizes = [len(fold["test_papers"]) for fold in rep["folds"]]
        assert max(sizes) - min(sizes) <= 1

    for task in ("temperature", "ph", "degradation"):
        for path in (MASTER / "views" / task).glob("*.jsonl"):
            if path.name == "exclusions.jsonl":
                continue
            view_papers = {row["paper_id"] for row in jsonl(path)}
            assert view_papers <= benchmark
            assert all(by_id[p]["is_benchmark_paper"] for p in view_papers)


def test_missing_labels_are_null_and_degradation_endpoints_are_separate():
    experiments = list(jsonl(MASTER / "database/experiments.jsonl"))
    assert len(experiments) == 5766
    assert any(e["label_status"]["temperature"] == "missing" for e in experiments)
    assert any(e["label_status"]["ph"] == "missing" for e in experiments)
    assert any(e["label_status"]["degradation"] == "missing" for e in experiments)
    for e in experiments:
        if e["optimum_status"]["temperature"] == "missing":
            assert e["temperature_optima_c"] is None
        else:
            assert e["temperature_optima_c"]
        if e["optimum_status"]["ph"] == "missing":
            assert e["ph_optima"] is None
        else:
            assert e["ph_optima"]
        assert set(e["degradation_endpoints"]) == {
            "mass_loss_percent", "depolymerization_percent", "conversion_percent",
        }
        for values in e["degradation_endpoints"].values():
            assert values is None or (values and all(0 <= v <= 100 for v in values))
        for value in e["temperature_optima_c"] or []:
            assert value > 0
        for value in e["ph_optima"] or []:
            assert 0 <= value <= 14
    # A pairwise-only experiment has task labels but no optimum; both states are explicit.
    assert any(
        e["label_status"]["ph"] == "present" and e["optimum_status"]["ph"] == "missing"
        for e in experiments
    )
    # No experiment is zero-filled merely because one task is absent.
    assert any(
        e["label_status"]["temperature"] == "missing" and e["label_status"]["ph"] == "present"
        for e in experiments
    )


def test_source_manifest_and_all_51_legacy_runs_still_match():
    meta = metadata()
    for path, info in meta["files"].items():
        actual = MASTER / path
        assert actual.is_file(), path
        assert sha256(actual) == info["sha256"], path
    extra = {
        p.relative_to(MASTER).as_posix()
        for p in MASTER.rglob("*") if p.is_file() and p.name != "metadata.json"
    }
    assert extra == set(meta["files"])

    for source in jsonl(MASTER / "database/sources.jsonl"):
        path = ROOT / source["path"]
        assert path.is_file()
        assert sha256(path) == source["sha256"], source["path"]

    registry = json.loads((ROOT / "runs/registry.json").read_text())
    legacy = [entry for entry in registry["runs"] if entry.get("legacy")]
    assert len(legacy) == 51
    tasks = Counter(entry["task"] for entry in legacy)
    assert tasks == {"temperature": 21, "ph": 28, "degradation": 2}
    for entry in legacy:
        run_meta = json.loads((ROOT / entry["path"] / "metadata.json").read_text())
        result = ROOT / run_meta["source_result"]
        assert result.is_file()
        assert sha256(result) == run_meta["source_result_sha256"]
