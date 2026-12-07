"""Build dataset v1.0.1 (PAZy-extended) from the archived pre-PAZy release.

v1.0.1 = PlasticDB-derived pre-PAZy v1.0.1 corpus (archived at
dataset/v1.0.1-prepazy) + validated PAZY activity-series labels:
  - optimal_temperature.jsonl: 899 published optima (byte-content identical) + the
    4 PAZY series optima whose DOI belongs to a benchmark paper (label_source
    C_pazy_series; peaks of >=3-temperature activity series, never single assay
    temperatures);
  - temperature_pairs.jsonl: 12,418 published comparisons (identical) + the 26
    attachable PAZY series comparisons (comparison_weight = 1/n per series,
    matching the benchmark's per-experiment normalization);
  - pazy_assays.jsonl, combined.jsonl (extended with provenance records),
    feature_schema.json (completeness recomputed), metadata.json.

The paper set is unchanged, so the cross_paper splits are regenerated
deterministically and must equal the v1.0.1 assignment (asserted by make_splits
comparison in the release procedure). Protocol v1.0 is untouched.

    python scripts/build_v1_0_1_pazy.py
"""
import json
from pathlib import Path
import shutil
from datetime import datetime, timezone

from merge_pazy import sha, write_json, write_lines

ROOT = Path(__file__).resolve().parents[1]
CAND = ROOT / "data/dataset/pazy_openplastic_candidate"
OUT = ROOT / "data/dataset/v1.0.1"
SRC = ROOT / "data/dataset/v1.0.1-prepazy"


def build():
    labels = json.loads((CAND / "pazy_series_labels.json").read_text())
    new_opt = labels["series_optima"]
    new_pairs = labels["series_comparisons"]
    assert len(new_opt) == 4 and len(new_pairs) == 26, (len(new_opt), len(new_pairs))

    src_opt = [json.loads(l) for l in (SRC / "optimal_temperature.jsonl").open()]
    src_pairs = [json.loads(l) for l in (SRC / "temperature_pairs.jsonl").open()]
    known_papers = {r["paper_id"] for r in src_opt} | {r["paper_id"] for r in src_pairs}

    opt_rows = []
    for i, r in enumerate(sorted(new_opt, key=lambda x: x["experiment_id"]), 1):
        assert r["paper_id"] in known_papers
        opt_rows.append({
            "id": f"pazy_optimal_{i:03d}",
            "experiment_id": r["experiment_id"],
            "paper_id": r["paper_id"],
            "paper_year": r["paper_year"],
            "doi": r["doi"],
            "polymer": r["polymer_family"],
            "polymer_full_name": None,
            "organism": None,
            "enzyme_id": None,
            "enzyme_sequence": None,
            "label_source": "C_pazy_series",
            "best_temperature": r["best_temperature"],
            "tested_temperatures": r["tested_temperatures"],
            "features": {},
        })
    pair_rows = []
    for i, r in enumerate(sorted(new_pairs, key=lambda x: (x["experiment_id"], x["temperature_1"])), 1):
        assert r["paper_id"] in known_papers
        pair_rows.append({
            "id": f"pazy_pair_{i:03d}",
            "experiment_id": r["experiment_id"],
            "paper_id": r["paper_id"],
            "paper_year": r["paper_year"],
            "doi": r["doi"],
            "polymer": r["polymer_family"],
            "polymer_full_name": None,
            "organism": None,
            "enzyme_id": None,
            "enzyme_sequence": None,
            "temperature_1": r["temperature_1"],
            "temperature_2": r["temperature_2"],
            "preferred": r["preferred"],
            "comparison_weight": r["comparison_weight"],
            "features": {},
        })

    # The published v1.0.1 scored set must survive untouched: same ids, same content.
    assert len({r["id"] for r in opt_rows + pair_rows}) == len(opt_rows) + len(pair_rows)
    assert all(r["experiment_id"] not in {x["experiment_id"] for x in src_opt} for r in opt_rows)

    if OUT.exists():
        raise SystemExit("v1.0.1 already exists; published dataset versions must not be overwritten")
    OUT.mkdir()

    write_lines(OUT / "optimal_temperature.jsonl", src_opt + opt_rows)
    write_lines(OUT / "temperature_pairs.jsonl", src_pairs + pair_rows)
    shutil.copyfile(SRC / "pazy_assays.jsonl", OUT / "pazy_assays.jsonl")

    # combined.jsonl: published union + provenance records for every derived label.
    with (OUT / "combined.jsonl").open("w") as fh:
        for line in (SRC / "combined.jsonl").open():
            fh.write(line if line.endswith("\n") else line + "\n")
        for r in opt_rows:
            src = next(x for x in new_opt if x["experiment_id"] == r["experiment_id"])
            fh.write(json.dumps({
                "id": "pazy_lbl_" + r["id"], "record_type": "pazy_series_optimum",
                "doi_normalized": r["doi"],
                "polymer_family_for_review": r["polymer"],
                "provenance": {"derived_by": "scripts/build_v1_0_1_pazy.py",
                               "extraction": src["provenance"]},
                "data": r,
            }) + "\n")
        for r in pair_rows:
            fh.write(json.dumps({
                "id": "pazy_lbl_" + r["id"], "record_type": "pazy_series_comparison",
                "doi_normalized": r["doi"],
                "polymer_family_for_review": r["polymer"],
                "provenance": {"derived_by": "scripts/build_v1_0_1_pazy.py",
                               "extraction": src["provenance"]},
                "data": r,
            }) + "\n")

    schema = json.loads((SRC / "feature_schema.json").read_text())
    all_opt = src_opt + opt_rows
    all_pairs = src_pairs + pair_rows
    for key, entry in schema["input_features"].items():
        for label, records in [("optimal", all_opt), ("pairs", all_pairs)]:
            entry["completeness_" + label] = round(
                sum(r["features"].get(key) is not None for r in records) / len(records), 4)
    write_json(OUT / "feature_schema.json", schema)

    old = json.loads((SRC / "metadata.json").read_text())
    meta = {
        "dataset_version": "v1.0.1",
        "protocol_version": old["protocol_version"],
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "task": old.get("task"),
        "sources": old.get("sources") if "sources" in old else old.get("source"),
        "description": (
            "v1.0.1 corpus (PlasticDB release 2026.48-derived optima and comparisons, "
            "PAZY assays supplementary) extended with validated PAZY activity-series "
            "labels: 4 series optima and 26 series comparisons whose DOI belongs to a "
            "benchmark paper. PAZY series optima are activity peaks of >=3-temperature "
            "series under one metric and unit (label_source C_pazy_series); single "
            "assay temperatures are never interpreted as optima. The scored-optimum "
            "paper set is unchanged from v1.0.1, so cross_paper fold assignments are "
            "inherited verbatim. Supersedes the pre-PAZy release archived at "
        "data/dataset/v1.0.1-prepazy. Derived by scripts/build_v1_0_1_pazy.py from "
            "scripts/extract_pazy_labels.py output."),
        "counts": {
            "optimal_temperature": len(all_opt), "temperature_pairs": len(all_pairs),
            "pazy_assays_supplementary": 1489,
            "pazy_series_optima_added": len(opt_rows),
            "pazy_series_comparisons_added": len(pair_rows),
        },
        "provenance": {
            "base": "data/dataset/v1.0.1 (frozen)",
            "extraction": "scripts/extract_pazy_labels.py",
            "labels": "data/dataset/pazy_openplastic_candidate/pazy_series_labels.json",
        },
    }
    if "licence" in old:
        meta["licence"] = dict(old["licence"])
    write_json(OUT / "metadata.json", meta)

    print(f"v1.0.1 (PAZy-extended) built: {len(all_opt)} optima (899 + {len(opt_rows)}), "
          f"{len(all_pairs)} pairs (12,418 + {len(pair_rows)})")


if __name__ == "__main__":
    build()
