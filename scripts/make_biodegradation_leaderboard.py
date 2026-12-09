"""Build the one-model-one-index degradation leaderboard.

Reads every ``results/biodegradation/<version>/models/*.json`` and writes
``leaderboard.json`` and ``leaderboard.csv`` in the same directory. Pure aggregation:
it never runs a model.

For ``biodegradation_v0.2`` result files the board has ONE ranking: the Degradation
Index (45% mass-loss score + 45% depolymerization score + 10% conversion score, each
endpoint score being ``100 - MAE``). Endpoint metrics remain in every model's detail
record. Raw percentage labels are never pooled across endpoints.

Archived Data 1.6 and unified ``v0.0.11`` boards keep their original endpoint-only /
weighted-summary schema exactly as published; the builder still rebuilds them from their
own result files when asked.

    python scripts/make_biodegradation_leaderboard.py --version v0.0.13
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmark.biodegradation import load_config, weighted_index  # noqa: E402
from scripts.leaderboard_selection import select_entries  # noqa: E402
from scripts.verify_biodegradation_results import verify  # noqa: E402

# The old v0.0.11 weighted summary is kept only for that archived board.
WEIGHTED_SCORE_VERSIONS = {"v0.0.11"}
WEIGHTED_SCORE_WEIGHTS = {
    "mass_loss_percent": 0.45,
    "depolymerization_percent": 0.45,
    "conversion_percent": 0.10,
}
INDEX_PROTOCOL = "biodegradation_v0.2"


def build_weighted_score(boards: dict[str, list[dict]], version: str):
    """Old v0.0.11 summary: combine existing endpoint scores; never retrain."""
    if version not in WEIGHTED_SCORE_VERSIONS:
        return None
    models: dict[str, dict] = {}
    for endpoint, weight in WEIGHTED_SCORE_WEIGHTS.items():
        for row in boards.get(endpoint, []):
            entry = models.setdefault(row["submission_id"], {
                "submission_id": row["submission_id"],
                "submission_name": row["submission_name"],
                "name": row["name"],
                "endpoints": {},
            })
            entry["endpoints"][endpoint] = {
                "weight": weight,
                "score": row["score"],
                "mae": row["mae"],
                "rmse": row["rmse"],
                "r2": row["r2"],
                "paper_macro_mae": row["paper_macro_mae"],
                "n_records": row["n_records"],
                "n_papers": row["n_papers"],
                "exploratory": row["exploratory"],
            }
    rows = []
    for entry in models.values():
        if set(entry["endpoints"]) != set(WEIGHTED_SCORE_WEIGHTS):
            continue
        entry["score"] = sum(
            weight * entry["endpoints"][endpoint]["score"]
            for endpoint, weight in WEIGHTED_SCORE_WEIGHTS.items())
        rows.append(entry)
    rows.sort(key=lambda row: (
        -row["score"],
        -row["endpoints"]["mass_loss_percent"]["score"],
        -row["endpoints"]["depolymerization_percent"]["score"],
        row["submission_id"],
    ))
    for rank, row in enumerate(rows, 1):
        row["rank"] = rank
    conversion = (boards.get("conversion_percent") or [{}])[0]
    return {
        "formula": ("0.45 * mass_loss_score + 0.45 * depolymerization_score "
                    "+ 0.10 * conversion_score"),
        "weights": dict(WEIGHTED_SCORE_WEIGHTS),
        "score_definition": ("Each component is the endpoint score (100 - MAE in "
                             "percentage points); the weighted score is on the same "
                             "0-100 scale."),
        "ranking": ("Weighted score descending; ties broken by mass-loss score, then "
                    "depolymerization score, then submission id."),
        "conversion_coverage": {
            "n_records": conversion.get("n_records"),
            "n_papers": conversion.get("n_papers"),
            "largest_paper_fraction": conversion.get("largest_paper_fraction"),
            "exploratory": conversion.get("exploratory"),
            "empty_folds": conversion.get("empty_folds"),
        },
        "models": rows,
    }


def _endpoint_detail(item: dict[str, Any], weight: float) -> dict[str, Any]:
    metrics = item["metrics"]
    return {
        "weight": weight,
        "score": metrics["score"],
        "mae": metrics["mae"],
        "rmse": metrics["rmse"],
        "r2": metrics["r2"],
        "paper_macro_mae": metrics["paper_macro_mae"],
        "score_sd": metrics.get("score_sd"),
        "n_records": item["n_records"],
        "n_papers": item["n_papers"],
        "largest_paper_fraction": item["largest_paper_fraction"],
        "exploratory": item["exploratory"],
        "evaluations_run": item["evaluations_run"],
        "expected_evaluations": item.get("expected_evaluations",
                                         item["evaluations_run"]),
        "empty_folds": len(item.get("empty_folds", [])),
    }


def _index_model(result: dict[str, Any], weights: dict[str, float]) -> dict[str, Any]:
    endpoints = result["endpoints"]
    details = {endpoint: _endpoint_detail(item, weights[endpoint])
               for endpoint, item in endpoints.items()}
    scores = {endpoint: details[endpoint]["score"] for endpoint in weights}
    index = weighted_index(scores, weights)
    return {
        "submission_id": result["submission"]["directory"],
        "submission_name": result["submission"]["name"],
        "name": result["submission"]["name"],
        "degradation_index": round(index, 6),
        "score": round(index, 6),
        "weighted_mae": round(100.0 - index, 6),
        "weights": dict(weights),
        "endpoints": details,
        "n_samples_per_repeat": result["metrics"].get("n_samples_per_repeat"),
        "train_seconds": result["metrics"].get("train_seconds"),
        "predict_seconds": result["metrics"].get("predict_seconds"),
    }


def _write_index_board(base: Path, version: str, config: dict[str, Any],
                       results: list[dict[str, Any]],
                       dataset_version: str, dataset_path: str,
                       schema_hashes: set[str]) -> None:
    weights = dict(config["score"]["weights"])
    entries = [_index_model(result, weights) for result in results]
    selected = select_entries(entries, "degradation", version)
    selected_ids = {row["submission_id"] for row in selected}
    selected_names = {row["submission_id"]: row["submission_name"] for row in selected}
    models = [row for row in entries if row["submission_id"] in selected_ids]
    for row in models:
        name = selected_names[row["submission_id"]]
        row["submission_name"] = name
        row["name"] = name
    models.sort(key=lambda row: (
        -row["degradation_index"],
        -row["endpoints"]["mass_loss_percent"]["score"],
        -row["endpoints"]["depolymerization_percent"]["score"],
        -row["endpoints"]["conversion_percent"]["score"],
        row["submission_id"],
    ))
    for rank, row in enumerate(models, 1):
        row["rank"] = rank

    endpoints_detail = {
        endpoint: [{"submission_id": row["submission_id"],
                    "submission_name": row["submission_name"],
                    "name": row["name"],
                    "rank": row["rank"],
                    **row["endpoints"][endpoint]}
                   for row in models]
        for endpoint in weights
    }
    conversion = (endpoints_detail.get("conversion_percent") or [{}])[0]
    board = {
        "task": "biodegradation_percentage",
        "results_version": version,
        "dataset_version": dataset_version,
        "dataset_path": dataset_path,
        "protocol_version": config["protocol_version"],
        "score_definition": (
            "Degradation Index = 0.45 * mass-loss score + 0.45 * "
            "depolymerization score + 0.10 * conversion score. Each endpoint score is "
            "100 - MAE in percentage points; raw labels are never pooled across "
            "endpoints."),
        "score": {
            "name": "Degradation Index",
            "formula": config["score"]["formula"],
            "weights": weights,
            "unit": "percent",
            "scale": 100,
            "ranking": ("Degradation Index descending; ties broken by mass-loss score, "
                        "then depolymerization score, then conversion score, then "
                        "submission id."),
            "definition": ("One endpoint-aware model per fold. Endpoint identity is "
                           "preserved for training/routing but is never a feature. "
                           "Endpoint metrics stay in each model's detail record."),
        },
        "combination": (
            "One endpoint-aware model and one weighted Degradation Index per model; "
            "endpoint metrics are retained for details."),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "input_schema_sha256": (next(iter(schema_hashes))
                                if len(schema_hashes) == 1 else None),
        "models": models,
        "endpoints": endpoints_detail,
        "caveat": (
            "Assay conditions are omitted. Conversion has only "
            f"{conversion.get('n_papers', 6)} papers and is exploratory. "
            "Paper splits are not sequence-disjoint."),
    }
    (base / "leaderboard.json").write_text(
        json.dumps(board, indent=2, allow_nan=False) + "\n")

    flat = []
    for row in models:
        item = {
            "rank": row["rank"],
            "submission_id": row["submission_id"],
            "submission_name": row["submission_name"],
            "degradation_index": row["degradation_index"],
            "weighted_mae": row["weighted_mae"],
        }
        for endpoint in weights:
            detail = row["endpoints"][endpoint]
            item[f"{endpoint}_weight"] = detail["weight"]
            for key in ("score", "mae", "rmse", "r2", "paper_macro_mae",
                        "n_records", "n_papers", "exploratory"):
                item[f"{endpoint}_{key}"] = detail[key]
        flat.append(item)
    if flat:
        with (base / "leaderboard.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(flat[0]))
            writer.writeheader()
            writer.writerows(flat)

    print("Degradation Index leaderboard")
    for row in models:
        print(row["rank"], row["submission_name"], "Index",
              round(row["degradation_index"], 3), "endpoints",
              {endpoint: round(row["endpoints"][endpoint]["score"], 3)
               for endpoint in weights})


def _write_archived_board(base: Path, version: str, config: dict[str, Any],
                          results: list[dict[str, Any]]) -> None:
    boards = {endpoint: [] for endpoint in config["task"]["endpoints"]}
    declared_datasets: set[str] = set()
    declared_paths: set[str] = set()
    schema_hashes: set[str] = set()
    for result in results:
        ev = result["evaluation"]
        declared_datasets.add(ev["dataset_version"])
        declared_paths.add(ev.get("dataset_path", "data/dataset/biodegradation/"
                                  + config["dataset_version"]))
        if ev.get("input_schema_sha256"):
            schema_hashes.add(ev["input_schema_sha256"])
        for endpoint, item in result["endpoints"].items():
            boards[endpoint].append({
                "submission_id": result["submission"]["directory"],
                "submission_name": result["submission"]["name"],
                **item["metrics"],
                "n_records": item["n_records"],
                "n_papers": item["n_papers"],
                "largest_paper_fraction": item["largest_paper_fraction"],
                "exploratory": item["exploratory"],
                "evaluations_run": item["evaluations_run"],
                "expected_evaluations": item.get("expected_evaluations",
                                                 item["evaluations_run"]),
                "empty_folds": len(item.get("empty_folds", [])),
            })

    entries = [row for rows in boards.values() for row in rows]
    selected = select_entries(entries, "degradation", version)
    selected_ids = {row["submission_id"] for row in selected}
    selected_names = {row["submission_id"]: row["submission_name"] for row in selected}
    for endpoint, rows in boards.items():
        boards[endpoint] = [row for row in rows
                            if row["submission_id"] in selected_ids]
        for row in boards[endpoint]:
            name = selected_names[row["submission_id"]]
            row["submission_name"] = name
            row["name"] = name
            row["rank"] = 0

    for rows in boards.values():
        rows.sort(key=lambda e: (e["mae"], e["rmse"], e["submission_id"]))
        for i, row in enumerate(rows, 1):
            row["rank"] = i

    if len(declared_datasets) > 1 or len(declared_paths) > 1:
        raise SystemExit(
            f"result files declare conflicting datasets: {declared_datasets} "
            f"{declared_paths}")
    dataset_version = next(iter(declared_datasets), config["dataset_version"])
    dataset_path = next(iter(declared_paths),
                        "data/dataset/biodegradation/" + config["dataset_version"])
    conversion_papers = (boards.get("conversion_percent") or [{}])[0].get("n_papers")
    weighted_board = build_weighted_score(boards, version)
    combination = (
        "Endpoint scores stay separate; the Data 2.0 board also reports a 45/45/10 "
        "weighted summary. Raw labels are never pooled across endpoints."
        if weighted_board is not None
        else "Endpoint scores are separate and are never averaged.")

    result = {
        "task": "biodegradation_percentage",
        "results_version": version,
        "dataset_version": dataset_version,
        "dataset_path": dataset_path,
        "protocol_version": config["protocol_version"],
        "score_definition": "100 - MAE (percentage points)",
        "combination": combination,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "input_schema_sha256": (next(iter(schema_hashes))
                                if len(schema_hashes) == 1 else None),
        "endpoints": boards,
        "caveat": (
            "Separate endpoint models; assay conditions are omitted. Conversion has "
            f"only {conversion_papers if conversion_papers is not None else 6} papers "
            "and is exploratory. Paper splits are not sequence-disjoint."
        ),
    }
    if weighted_board is not None:
        result["weighted_score"] = weighted_board
    (base / "leaderboard.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n")
    flat = [dict(endpoint=k, **row) for k, rows in boards.items() for row in rows]
    if flat:
        with (base / "leaderboard.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(flat[0]))
            writer.writeheader()
            writer.writerows(flat)
    if weighted_board:
        weighted_rows = []
        coverage = weighted_board["conversion_coverage"]
        for row in weighted_board["models"]:
            components = row["endpoints"]
            weighted_rows.append({
                "rank": row["rank"],
                "submission_id": row["submission_id"],
                "submission_name": row["submission_name"],
                "weighted_score": round(row["score"], 6),
                "formula": weighted_board["formula"],
                **{f"{endpoint}_weight": weight
                   for endpoint, weight in WEIGHTED_SCORE_WEIGHTS.items()},
                **{f"{endpoint}_score": components[endpoint]["score"]
                   for endpoint in WEIGHTED_SCORE_WEIGHTS},
                **{f"{endpoint}_mae": components[endpoint]["mae"]
                   for endpoint in WEIGHTED_SCORE_WEIGHTS},
                "conversion_n_records": coverage["n_records"],
                "conversion_n_papers": coverage["n_papers"],
                "conversion_largest_paper_fraction": coverage["largest_paper_fraction"],
                "conversion_empty_folds": coverage["empty_folds"],
                "conversion_exploratory": coverage["exploratory"],
            })
        with (base / "weighted_leaderboard.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(weighted_rows[0]))
            writer.writeheader()
            writer.writerows(weighted_rows)
    for endpoint, rows in boards.items():
        for row in rows:
            print(endpoint, row["submission_name"], "MAE", round(row["mae"], 3),
                  "RMSE", round(row["rmse"], 3), "R2",
                  None if row["r2"] is None else round(row["r2"], 3),
                  "Score", round(row["score"], 3))
    if weighted_board:
        for row in weighted_board["models"]:
            print("weighted", row["submission_name"], "Score", round(row["score"], 3))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default=None,
                    help="results version (default: config results_version)")
    args = ap.parse_args()

    config = load_config()
    version = args.version or config["results_version"]
    base = ROOT / "results/biodegradation" / version
    paths = sorted((base / "models").glob("*.json"))
    if not paths:
        raise SystemExit(f"No results to build for {version}")
    results = [verify(path, config) for path in paths]
    protocols = {result["evaluation"]["protocol_version"] for result in results}
    if len(protocols) > 1:
        raise SystemExit(f"result files declare conflicting protocols: {protocols}")
    protocol = next(iter(protocols))
    schema_hashes = {result["evaluation"]["input_schema_sha256"]
                     for result in results
                     if result["evaluation"].get("input_schema_sha256")}
    declared_datasets = {result["evaluation"]["dataset_version"]
                         for result in results}
    declared_paths = {result["evaluation"].get("dataset_path")
                      for result in results}
    if len(declared_datasets) > 1 or len(declared_paths) > 1:
        raise SystemExit(
            f"result files declare conflicting datasets: {declared_datasets} "
            f"{declared_paths}")
    dataset_version = next(iter(declared_datasets), config["dataset_version"])
    dataset_path = next(iter(declared_paths),
                        "data/dataset/biodegradation/" + config["dataset_version"])
    if protocol == INDEX_PROTOCOL:
        _write_index_board(base, version, config, results, dataset_version,
                           dataset_path, schema_hashes)
    else:
        _write_archived_board(base, version, config, results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
