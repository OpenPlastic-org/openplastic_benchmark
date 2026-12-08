"""Chronological release and dataset catalogs: stable labels, preserved paths/SHAs."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RELEASES = json.loads((ROOT / "releases.json").read_text())
TASKS = ("temperature", "optimal_ph", "degradation")


def _release_entries():
    return RELEASES["releases"]


def _dataset_entries():
    return RELEASES["datasets"]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def test_labels_are_unique_and_ordered():
    labels = [r["release"] for r in _release_entries()]
    assert labels == sorted(labels, key=lambda v: tuple(int(p) for p in v[1:].split(".")))
    assert len(labels) == len(set(labels))
    assert labels[0] == "v0.0.1"


def test_every_release_documents_dataset_protocol_and_changes():
    for release in _release_entries():
        assert release["released_utc"].endswith("Z")
        assert release["status"] in {"current", "archived"}
        assert release["tasks"]
        for task, entry in release["tasks"].items():
            assert task in TASKS
            for field in ("dataset_name", "dataset_version", "dataset_path",
                          "protocol_version", "results_dir", "dataset_card",
                          "major_changes"):
                assert entry.get(field), (release["release"], task, field)
            assert (ROOT / entry["dataset_path"]).is_dir()
            assert (ROOT / entry["dataset_card"]).is_file()


def test_result_directories_are_unique_per_task_and_never_renamed():
    seen = {}
    for release in _release_entries():
        for task, entry in release["tasks"].items():
            results_dir = entry["results_dir"]
            key = (task, results_dir)
            assert key not in seen, (key, seen.get(key), release["release"])
            seen[key] = release["release"]
            assert (ROOT / results_dir).is_dir(), results_dir


def test_latest_points_at_the_most_recent_release_for_each_task():
    by_label = {r["release"]: r for r in _release_entries()}
    order = [r["release"] for r in _release_entries()]
    current = [r["release"] for r in _release_entries() if r["status"] == "current"]
    assert len(current) == 1
    assert current[0] == order[-1]
    for task, label in RELEASES["latest"].items():
        assert task in by_label[label]["tasks"]
        # A single-task release must not relabel another task's unchanged board.
        newest = max(index for index, release in enumerate(order)
                     if task in by_label[release]["tasks"])
        assert label == order[newest], (task, label, order[newest])


def test_every_published_results_board_is_catalogued():
    published = set()
    for path in (ROOT / "results").glob("*/leaderboard.json"):
        published.add(path.parent.relative_to(ROOT).as_posix())
    for path in (ROOT / "results" / "ph").glob("*/leaderboard.json"):
        published.add(path.parent.relative_to(ROOT).as_posix())
    for path in (ROOT / "results" / "biodegradation").glob("*/leaderboard.json"):
        published.add(path.parent.relative_to(ROOT).as_posix())
    catalogued = {entry["results_dir"]
                  for release in _release_entries()
                  for entry in release["tasks"].values()}
    assert published <= catalogued, sorted(published - catalogued)


def test_aliases_and_release_labels_do_not_collide_within_a_task():
    prefixes = {"temperature": ("temperature/",),
                "optimal_ph": ("ph/",),
                "degradation": ("degradation/", "biodegradation/")}
    for task in TASKS:
        seen = {}
        for release in _release_entries():
            entry = release["tasks"].get(task)
            if not entry:
                continue
            aliases = {Path(entry["results_dir"]).name,
                       *release.get("version_aliases", []),
                       *(a.split("/", 1)[1] for a in release.get("aliases", [])
                         if a.startswith(prefixes[task]))}
            for alias in aliases:
                assert alias not in seen or seen[alias] == release["release"], (
                    task, alias, seen.get(alias), release["release"])
                seen[alias] = release["release"]


def test_dataset_labels_are_chronological_and_unique():
    labels = [d["data_label"] for d in _dataset_entries()]
    assert labels == [f"Data 1.{i}" for i in range(len(labels) - 1)] + ["Data 2.0"]
    assert RELEASES["dataset_naming"]["historical_range"] == "Data 1.0 - Data 1.6"
    assert RELEASES["dataset_naming"]["current"] == "Data 2.0"
    assert labels[-1] == RELEASES["dataset_naming"]["current"]


def test_dataset_entries_preserve_paths_provenance_and_sha():
    for dataset in _dataset_entries():
        assert dataset["status"] in {"archived", "current"}
        assert dataset["task"] in {*TASKS, "master"}
        assert dataset["dataset_version"] and dataset["original_name"]
        assert dataset["description"] and dataset["content_note"]
        assert dataset["aliases"]
        assert (ROOT / dataset["path"]).is_dir(), dataset["path"]
        assert (ROOT / dataset["metadata"]).is_file(), dataset["metadata"]
        assert (ROOT / dataset["dataset_card"]).is_file(), dataset["dataset_card"]
        assert dataset["files_sha256"], dataset["data_label"]
        for name, expected in dataset["files_sha256"].items():
            path = ROOT / dataset["path"] / name
            assert path.is_file(), (dataset["data_label"], name)
            assert _sha256(path) == expected, (dataset["data_label"], name)
        for name, expected in dataset.get("shared_files_sha256", {}).items():
            path = ROOT / name
            assert path.is_file(), (dataset["data_label"], name)
            assert _sha256(path) == expected, (dataset["data_label"], name)


def test_same_old_versions_are_distinguished_by_path_and_content():
    by_version = {}
    for dataset in _dataset_entries():
        by_version.setdefault(dataset["dataset_version"], []).append(dataset)
    repeated = {version: rows for version, rows in by_version.items() if len(rows) > 1}
    assert {"v1.0.1", "v0.0.1"} <= set(repeated)
    for version, rows in repeated.items():
        paths = {row["path"] for row in rows}
        assert len(paths) == len(rows), (version, paths)
        for row in rows:
            assert row["files_sha256"], (version, row["data_label"])
    # The two v1.0.1 and the two v0.0.1 datasets differ in their file manifests, not
    # just their paths. The same-version pairs also expose different label files:
    # Data 1.1/1.2 keep temperature labels at the dataset root, while Data 2.0 keeps
    # them under views/temperature/.
    for version in ("v1.0.1", "v0.0.1"):
        rows = repeated[version]
        signatures = {
            hashlib.sha256(
                json.dumps(row["files_sha256"], sort_keys=True).encode()).hexdigest()
            for row in rows
        }
        assert len(signatures) == len(rows), version
    prepazy, combined = repeated["v1.0.1"]
    assert (prepazy["files_sha256"]["optimal_temperature.jsonl"]
            != combined["files_sha256"]["optimal_temperature.jsonl"])
    historical, master = repeated["v0.0.1"]
    assert historical["path"] == "data/dataset/v0.0.1"
    assert master["path"] == "data/master/v0.0.1"
    # The master reuses the historical temperature labels verbatim (same SHA) but is
    # a different object: it also carries the pH, degradation and shared-split files.
    assert (historical["files_sha256"]["optimal_temperature.jsonl"]
            == master["files_sha256"]["views/temperature/optimal_temperature.jsonl"])
    assert "database/labels.jsonl" in master["files_sha256"]
    assert "database/labels.jsonl" not in historical["files_sha256"]


def test_every_release_task_names_a_catalogued_dataset():
    datasets = {d["data_label"]: d for d in _dataset_entries()}
    releases = {r["release"]: r for r in _release_entries()}
    for dataset in _dataset_entries():
        first = releases[dataset["first_release"]]
        assert any(entry["data_label"] == dataset["data_label"]
                   for entry in first["tasks"].values()), dataset["data_label"]
    for release in _release_entries():
        for task, entry in release["tasks"].items():
            dataset = datasets[entry["data_label"]]
            expected_task = "master" if entry["data_label"] == "Data 2.0" else task
            assert dataset["task"] == expected_task, (release["release"], task)
            for field in ("dataset_version", "path", "dataset_card"):
                entry_key = "dataset_path" if field == "path" else field
                assert entry[entry_key] == dataset[field], (
                    release["release"], task, field)
            assert entry["dataset_name"].startswith(entry["data_label"])
            assert entry["original_dataset_name"]
            assert entry["dataset_aliases"] == dataset["aliases"]
