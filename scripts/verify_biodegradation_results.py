"""Recompute every endpoint score and the Degradation Index from OOF predictions.

The verifier is self-describing: result files record their dataset path, view and
protocol. New ``biodegradation_v0.2`` files are checked against the master degradation
view, the shared paper split, and the endpoint-aware contract. Archived files from Data
1.6 and the first unified Data 2.0 board (``biodegradation_v0.1``) keep verifying against
their original endpoint-only schema.

    python scripts/verify_biodegradation_results.py                 # current board
    python scripts/verify_biodegradation_results.py --version v0.0.11
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmark.biodegradation import (  # noqa: E402
    file_sha,
    load_config,
    load_records,
    metrics,
    validate_prediction,
    weighted_index,
)

INDEX_PROTOCOL = "biodegradation_v0.2"
SUPPORTED_PROTOCOLS = {"biodegradation_v0.1", INDEX_PROTOCOL}


def _load_source(result: dict, config: dict):
    """Return (records, splits, measurements_path, split_path, schema_path)."""
    ev = result["evaluation"]
    dataset_path = ev.get("dataset_path")
    if dataset_path:
        base = ROOT / dataset_path
        view = ev.get("view", "views/degradation/measurements.jsonl")
        measurements = ROOT / view if view.startswith(dataset_path) else base / view
        split_path = ROOT / ev["splits_path"]
        schema_path = base / "views/degradation/feature_schema.json"
        records = [json.loads(line) for line in measurements.open() if line.strip()]
    else:
        base = ROOT / "data/dataset/biodegradation" / config["dataset_version"]
        measurements = base / "measurements.jsonl"
        split_path = (ROOT / "data/splits/biodegradation"
                      / config["dataset_version"] / "cross_paper.json")
        schema_path = base / "feature_schema.json"
        records = load_records()
    return records, json.loads(split_path.read_text()), measurements, split_path, schema_path


def _verify_endpoint(item: dict, endpoint: str, records: list[dict], splits: dict,
                     n_repeats: int, n_folds: int, all_fold_pairs: set,
                     paper_counts: dict, truth: dict) -> list[dict]:
    expected_per_endpoint = int(item.get("expected_evaluations",
                                         n_repeats * n_folds))
    assert item["evaluations_run"] == expected_per_endpoint
    assert item["n_records"] == len(truth)
    assert item["n_papers"] == len(paper_counts)
    assert np.isclose(item["largest_paper_fraction"],
                      max(paper_counts.values()) / len(truth))
    assert item["exploratory"] == (len(paper_counts) < 20)
    empty = {(a["repeat"], a["fold"]) for a in item.get("empty_folds", [])}
    assert len(item["fold_selection"]) == len(all_fold_pairs - empty)
    assert {(a["repeat"], a["fold"]) for a in item["fold_selection"]} == (
        all_fold_pairs - empty)
    for repeat, fold in empty:
        fold_entry = splits["repeats"][repeat]["folds"][fold]
        test_papers = set(fold_entry["test_papers"]
                          if isinstance(fold_entry, dict) else fold_entry)
        assert not test_papers & set(paper_counts)
    for audit in item["fold_selection"]:
        fold_entry = splits["repeats"][audit["repeat"]]["folds"][audit["fold"]]
        test_papers = set(fold_entry["test_papers"]
                          if isinstance(fold_entry, dict) else fold_entry)
        train_papers = set(paper_counts) - test_papers
        for inner in audit["selection"].get("inner_folds", []):
            a, b = set(inner["training_papers"]), set(inner["validation_papers"])
            assert not a & b and a | b == train_papers and not (a | b) & test_papers
    assert len(item["predictions"]) == n_repeats * len(truth)
    per_repeat = []
    for repeat in range(n_repeats):
        pred = [p for p in item["predictions"] if p["repeat"] == repeat]
        assert len(pred) == len(truth) and {p["id"] for p in pred} == set(truth)
        for p in pred:
            row = truth[p["id"]]
            assert row["degradation_percent"] == p["y_true"]
            assert row["paper_id"] == p["paper_id"]
            fold_entry = splits["repeats"][repeat]["folds"][p["fold"]]
            fold_papers = set(fold_entry["test_papers"]
                              if isinstance(fold_entry, dict) else fold_entry)
            assert p["paper_id"] in fold_papers
            validate_prediction(p["pred"])
        metric = metrics([p["y_true"] for p in pred],
                         [p["pred"] for p in pred],
                         [p["paper_id"] for p in pred])
        for key in ("mae", "rmse", "r2", "score", "paper_macro_mae"):
            assert np.isclose(metric[key], item["per_repeat"][repeat][key], atol=1e-8)
        per_repeat.append(metric)
    for key in ("mae", "rmse", "r2", "score", "paper_macro_mae"):
        assert np.isclose(np.mean([m[key] for m in per_repeat]),
                          item["metrics"][key], atol=1e-8)
    assert np.isclose(item["metrics"]["score"], 100 - item["metrics"]["mae"])
    return per_repeat


def verify(path: Path, config: dict | None = None) -> dict:
    config = config or load_config()
    result = json.loads(Path(path).read_text())
    ev = result["evaluation"]
    records, splits, measurements, split_path, schema_path = _load_source(result, config)

    n_repeats = int(ev.get("n_repeats", config["evaluation"]["n_repeats"]))
    n_folds = int(ev.get("n_folds", config["evaluation"]["n_folds"]))
    all_fold_pairs = {(r, f) for r in range(n_repeats) for f in range(n_folds)}

    protocol = ev["protocol_version"]
    assert protocol in SUPPORTED_PROTOCOLS, protocol
    assert ev["status"] == "completed"
    assert ev["dataset_sha256"] == file_sha(measurements)
    assert ev["splits_sha256"] == file_sha(split_path)
    assert ev["input_schema_sha256"] == file_sha(schema_path)
    assert set(result["endpoints"]) == set(config["task"]["endpoints"])

    if protocol == INDEX_PROTOCOL:
        assert ev["evaluations_run"] == n_repeats * n_folds
        assert ev["expected_evaluations"] == n_repeats * n_folds
        assert ev["prediction"]["endpoint_as_feature"] is False
        weights = dict(config["score"]["weights"])
        assert result["score"]["weights"] == weights
        assert result["score"]["formula"] == config["score"]["formula"]
        assert result["metrics"]["weights"] == weights
        assert result["metrics"]["formula"] == config["score"]["formula"]
    else:
        assert ev["evaluations_run"] == sum(
            int(item.get("expected_evaluations", n_repeats * n_folds))
            for item in result["endpoints"].values())

    for endpoint, item in result["endpoints"].items():
        truth = {r["id"]: r for r in records if r["endpoint"] == endpoint}
        paper_counts = {paper: sum(r["paper_id"] == paper for r in truth.values())
                        for paper in {r["paper_id"] for r in truth.values()}}
        _verify_endpoint(item, endpoint, records, splits, n_repeats, n_folds,
                         all_fold_pairs, paper_counts, truth)

    if protocol == INDEX_PROTOCOL:
        weights = dict(config["score"]["weights"])
        endpoint_scores = {endpoint: item["metrics"]["score"]
                           for endpoint, item in result["endpoints"].items()}
        expected_index = weighted_index(endpoint_scores, weights)
        assert np.isclose(result["score"]["value"], expected_index, atol=1e-8)
        assert np.isclose(result["metrics"]["degradation_index"],
                          expected_index, atol=1e-8)
        assert np.isclose(result["metrics"]["score"], expected_index, atol=1e-8)
        assert np.isclose(result["metrics"]["overall_score"],
                          expected_index, atol=1e-8)
        by_repeat: dict[int, dict[str, float]] = {}
        for endpoint, item in result["endpoints"].items():
            for metric in item["per_repeat"]:
                by_repeat.setdefault(int(metric["repeat"]), {})[endpoint] = \
                    float(metric["score"])
        reported = {int(row["repeat"]): row for row in result["metrics"]["per_repeat"]}
        for repeat, scores in by_repeat.items():
            assert set(scores) == set(weights)
            assert np.isclose(reported[repeat]["degradation_index"],
                              weighted_index(scores, weights), atol=1e-8)
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default=None,
                    help="results version (default: config results_version)")
    args = ap.parse_args()
    config = load_config()
    version = args.version or config["results_version"]
    files = sorted((ROOT / "results/biodegradation" / version / "models").glob("*.json"))
    if not files:
        raise SystemExit(f"No results to verify for {version}")
    for path in files:
        verify(path, config)
        print("Verified", path.name)
    print(f"\n{len(files)}/{len(files)} degradation result file(s) verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
