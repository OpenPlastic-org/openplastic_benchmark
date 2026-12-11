"""Read-only checks for the additive Data 2.1 master dataset v0.1.0."""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MASTER = ROOT / "data" / "master" / "v0.1.0"
BASE = ROOT / "data" / "master" / "v0.0.1"

pytestmark = pytest.mark.skipif(
    not all(
        (MASTER / name).exists()
        for name in (
            "database/labels.jsonl",
            "database/evidence.jsonl",
            "database/experiments.jsonl",
            "database/papers.jsonl",
            "database/readout_disagreements.jsonl",
            "views/degradation/exclusions.jsonl",
            "views/degradation/measurements.jsonl",
            "views/ph/optimal_ph.jsonl",
            "views/ph/ph_pairs.jsonl",
            "views/temperature/optimal_temperature.jsonl",
            "views/temperature/temperature_pairs.jsonl",
        )
    ),
    reason="Data 2.1 payload is absent; restore it with scripts/fetch_data_2_1.py",
)

VIEW_FILES = (
    "views/temperature/optimal_temperature.jsonl",
    "views/temperature/temperature_pairs.jsonl",
    "views/ph/optimal_ph.jsonl",
    "views/ph/ph_pairs.jsonl",
    "views/degradation/measurements.jsonl",
)
EXPECTED_VIEWS = {
    "views/temperature/optimal_temperature.jsonl": 925,
    "views/temperature/temperature_pairs.jsonl": 12803,
    "views/ph/optimal_ph.jsonl": 1983,
    "views/ph/ph_pairs.jsonl": 21443,
    "views/degradation/measurements.jsonl": 5243,
}
EXPECTED_RECORD_TYPES = {
    "temperature_optimum": 925,
    "temperature_pair": 12803,
    "ph_optimum": 1983,
    "ph_pair": 21443,
    "degradation_measurement": 5243,
}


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


def test_version_counts_and_files():
    meta = metadata()
    assert meta["dataset_version"] == "v0.1.0"
    assert meta["dataset_label"] == "Data 2.1"
    assert meta["namespace"] == "master"
    assert meta["frozen_inputs"]["data_2_0_master"] == "data/master/v0.0.1"
    assert meta["counts"]["papers"] == 1148
    assert meta["counts"]["papers_with_doi"] == 615
    assert meta["counts"]["papers_without_doi"] == 533
    assert meta["counts"]["label_records"] == 42397
    assert meta["counts"]["evidence_records"] == 64224
    assert meta["counts"]["experiments"] == 5766
    assert meta["counts"]["view_records"] == {
        **EXPECTED_VIEWS,
        "views/degradation/exclusions.jsonl": 7016,
    }
    for task in ("temperature", "ph", "degradation"):
        counts = meta["counts"]["tasks"][task]
        assert counts["before_records"] == counts["after_records"]
        assert counts["excluded_records"] == 0
        assert counts["label_validation_after"]["missing_values" if task == "degradation"
               else "missing_optimum_value"] == 0

    # The manifest must describe every file except metadata itself.
    on_disk = {
        p.relative_to(MASTER).as_posix()
        for p in MASTER.rglob("*") if p.is_file() and p.name != "metadata.json"
    }
    assert on_disk == set(meta["files"])
    for path, info in meta["files"].items():
        assert sha256(MASTER / path) == info["sha256"], path


def test_views_reconcile_with_labels_and_do_not_leak_targets():
    labels = list(jsonl(MASTER / "database/labels.jsonl"))
    by_source = {(r["task"], r["source_record_id"]): r for r in labels}
    assert len(by_source) == len(labels) == 42397
    assert Counter(r["record_type"] for r in labels) == EXPECTED_RECORD_TYPES
    assert {r["view_status"] for r in labels} == {"kept"}

    seen: set[tuple[str, str]] = set()
    view_counts: Counter[str] = Counter()
    class_present: Counter[str] = Counter()
    class_total: Counter[str] = Counter()
    for path in VIEW_FILES:
        task = path.split("/")[1]
        for row in jsonl(MASTER / path):
            record_id = (task, row["id"])
            assert record_id not in seen, record_id
            seen.add(record_id)
            label = by_source.get(record_id)
            assert label is not None, record_id
            assert label["task"] == task
            view_counts[label["record_type"]] += 1

            features = row.get("features") or {}
            if task == "temperature":
                assert "temperature_c" not in features
                assert "best_temperature" not in features
            elif task == "ph":
                assert "ph" not in features
                assert "best_ph" not in features
            else:
                assert "degradation_percent" not in features
                assert "endpoint" not in features

            # Every non-null condition/feature has field-level provenance.
            condition_fields = (row.get("condition_provenance") or {}).get("fields") or {}
            assert set((row.get("conditions") or {})) == set(condition_fields)
            described: set[str] = set()
            for group in (row.get("feature_provenance") or {}).values():
                described.update(group.get("fields") or [])
            assert set(features) <= described

            class_total[task] += 1
            if features.get("polymer_class") is not None:
                class_present[task] += 1

    assert seen == set(by_source)
    assert view_counts == Counter(EXPECTED_RECORD_TYPES)
    for task, total in class_total.items():
        assert class_present[task] / total > 0.95, (task, class_present[task], total)


def test_polymer_vocabulary_and_mapping():
    mapping = list(jsonl(MASTER / "database/polymer_mapping.jsonl"))
    labels = list(jsonl(MASTER / "database/labels.jsonl"))
    assert len(mapping) == 62
    assert sum(r["n_records"] for r in mapping) == sum(1 for r in labels if r["polymer"])
    assert {r["mapping_status"] for r in mapping} <= {
        "exact_alias", "curated_alias", "generic_other", "unmapped"}
    vocabulary = list(jsonl(MASTER / "database/polymer_vocabulary.jsonl"))
    assert all(v["polymer_id"].startswith(("plasticdb:", "unmapped:"))
               for v in vocabulary)
    assert any(v.get("polymer_class_source") == "curated" for v in vocabulary)


def test_sequences_and_embeddings_are_consistent():
    for path in VIEW_FILES:
        for row in jsonl(MASTER / path):
            sequence = row.get("enzyme_sequence")
            identity = row.get("enzyme_identity") or {}
            if sequence and identity.get("sequence_sha256"):
                assert hashlib.sha256(sequence.encode()).hexdigest() == \
                    identity["sequence_sha256"]
            if row.get("sequence_embedding") is not None:
                assert row["sequence_embedding"], row["id"]
            features = row.get("features") or {}
            if features.get("esm_pc0") is not None:
                assert len([k for k in features if k.startswith("esm_pc")]) == 16


def test_labels_are_unchanged_and_conflicts_are_retained():
    old = {
        r["record_id"]: (
            r["task"], r["record_type"], r["paper_id"], r["experiment_uid"],
            r["label_source"], r["source_record_id"], r["labels"],
        )
        for r in jsonl(BASE / "database/labels.jsonl")
    }
    new = {
        r["record_id"]: (
            r["task"], r["record_type"], r["paper_id"], r["experiment_uid"],
            r["label_source"], r["source_record_id"], r["labels"],
        )
        for r in jsonl(MASTER / "database/labels.jsonl")
    }
    assert new == old

    flags_by_id = {
        r["record_id"]: set(r.get("quality_flags") or [])
        for r in jsonl(MASTER / "database/labels.jsonl")
    }
    for name, flag in (("label_conflicts.jsonl", "candidate_conflicting"),
                       ("label_duplicates.jsonl", "candidate_duplicate_context")):
        rows = list(jsonl(MASTER / "database" / name))
        assert rows, name
        for group in rows:
            for record in group["records"]:
                assert any(f.startswith(flag)
                           for f in flags_by_id[record["record_id"]])


def test_boundary_and_label_ranges():
    degree = {r["record_id"]: r for r in jsonl(MASTER / "database/labels.jsonl")}
    temp_opt = [r for r in degree.values() if r["record_type"] == "temperature_optimum"]
    ph_opt = [r for r in degree.values() if r["record_type"] == "ph_optimum"]
    deg = [r for r in degree.values() if r["record_type"] == "degradation_measurement"]

    assert len(temp_opt) == 925 and len(ph_opt) == 1983 and len(deg) == 5243
    assert all(r["labels"]["best_temperature"] is not None for r in temp_opt)
    assert all(r["labels"]["best_ph"] is not None for r in ph_opt)
    assert all(r["labels"]["degradation_percent"] is not None for r in deg)
    assert all(0 <= r["labels"]["degradation_percent"] <= 100 for r in deg)
    assert all(0 <= r["labels"]["best_ph"] <= 14 for r in ph_opt)
    assert all(r["labels"]["best_temperature"] > 0 for r in temp_opt)

    # Boundary and pair-endpoint flags are annotations, never label changes.
    assert sum("boundary_optimum" in (r.get("quality_flags") or [])
               for r in temp_opt + ph_opt) > 0
    assert sum("pair_endpoint_optimum" in (r.get("quality_flags") or [])
               for r in temp_opt + ph_opt) > 0
    assert sum("boundary_value" in (r.get("quality_flags") or []) for r in deg) == 794


def test_shared_split_is_anchored_and_leak_free():
    old = json.loads((BASE / "splits/cross_paper.json").read_text())
    new = json.loads((MASTER / "splits/cross_paper.json").read_text())
    assert new["n_benchmark_papers"] == 554
    assert new["n_new_papers"] == 0
    assert new["n_removed_papers"] == 0
    for old_rep, new_rep in zip(old["repeats"], new["repeats"]):
        old_folds = {p: f["fold"] for f in old_rep["folds"] for p in f["test_papers"]}
        new_folds = {p: f["fold"] for f in new_rep["folds"] for p in f["test_papers"]}
        assert new_folds == old_folds
    for rep in new["repeats"]:
        papers = [p for fold in rep["folds"] for p in fold["test_papers"]]
        assert len(papers) == len(set(papers)) == 554
        sizes = [len(fold["test_papers"]) for fold in rep["folds"]]
        assert max(sizes) - min(sizes) <= 1

    # No label may belong to a paper outside the benchmark split.
    benchmark = {p for rep in new["repeats"] for fold in rep["folds"]
                 for p in fold["test_papers"]}
    for r in jsonl(MASTER / "database/labels.jsonl"):
        assert r["paper_id"] in benchmark
