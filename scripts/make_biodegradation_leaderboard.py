"""Per-endpoint boards plus the declared weighted summary.

Reads every ``results/biodegradation/<version>/models/*.json`` and writes
``leaderboard.json`` and ``leaderboard.csv`` in the same directory. Pure aggregation:
it never runs a model. Archived Data 1.6 results and unified Data 2.0 results use the
same builder because the verifier reads each result file's own dataset declaration.

The Data 2.0 board also publishes a weighted summary: 45% mass loss, 45%
depolymerization and 10% conversion. Each component is still the endpoint's own
``100 - MAE`` score; raw percentage labels are never pooled across endpoints. This is
a leaderboard aggregate, not a replacement for the individual endpoint boards. The
archived Data 1.6 board keeps its original endpoint-only schema.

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

# The weighted summary is published for the unified Data 2.0 release. The archived
# Data 1.6 board remains exactly as published under its original endpoint-only schema.
WEIGHTED_SCORE_VERSIONS = {"v0.0.11"}
WEIGHTED_SCORE_WEIGHTS = {
    "mass_loss_percent": 0.45,
    "depolymerization_percent": 0.45,
    "conversion_percent": 0.10,
}


def build_weighted_score(boards: dict[str, list[dict]], version: str):
    """Combine existing endpoint scores; never recompute or retrain a model."""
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
