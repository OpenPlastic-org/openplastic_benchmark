"""Separate endpoint boards; incompatible percentages are never averaged together.

Reads every ``results/biodegradation/<version>/models/*.json`` and writes
``leaderboard.json`` and ``leaderboard.csv`` in the same directory. Pure aggregation:
it never runs a model. Archived Data 1.6 results and unified Data 2.0 results use the
same builder because the verifier reads each result file's own dataset declaration.

    python scripts/make_biodegradation_leaderboard.py --version v0.0.11
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmark.biodegradation import load_config  # noqa: E402
from scripts.leaderboard_selection import select_entries  # noqa: E402
from scripts.verify_biodegradation_results import verify  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default=None,
                    help="results version (default: config results_version)")
    args = ap.parse_args()

    config = load_config()
    version = args.version or config["results_version"]
    base = ROOT / "results/biodegradation" / version
    boards = {endpoint: [] for endpoint in config["task"]["endpoints"]}
    declared_datasets: set[str] = set()
    declared_paths: set[str] = set()
    schema_hashes: set[str] = set()

    for path in sorted((base / "models").glob("*.json")):
        result = verify(path, config)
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
    # Curate active rosters and apply the catalog's display names. Archived boards keep
    # the names they were published under; current boards use the algorithm-based name.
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

    result = {
        "task": "biodegradation_percentage",
        "results_version": version,
        "dataset_version": dataset_version,
        "dataset_path": dataset_path,
        "protocol_version": config["protocol_version"],
        "score_definition": "100 - MAE (percentage points)",
        "combination": "Endpoint scores are separate and are never averaged.",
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
    (base / "leaderboard.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n")
    flat = [dict(endpoint=k, **row) for k, rows in boards.items() for row in rows]
    if flat:
        with (base / "leaderboard.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(flat[0]))
            writer.writeheader()
            writer.writerows(flat)
    for endpoint, rows in boards.items():
        for row in rows:
            print(endpoint, row["submission_name"], "MAE", round(row["mae"], 3),
                  "RMSE", round(row["rmse"], 3), "R2",
                  None if row["r2"] is None else round(row["r2"], 3),
                  "Score", round(row["score"], 3))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
