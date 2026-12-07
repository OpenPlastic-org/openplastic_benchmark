"""Describe the optimal-pH dataset version: counts, distributions, folds.

    python scripts/make_ph_statistics.py --dataset-version v0.1.0
        ->  results/ph/<results_version>/statistics.json

pH analogue of scripts/make_statistics.py; reads dataset/ph/<version> and
splits/ph/<version>, and the pH config. The temperature tool is untouched.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmark.metrics import group_of                    # noqa: E402
from benchmark.ph_task import load_ph_config, load_ph_dataset, load_ph_splits  # noqa: E402
from benchmark.splits import partition                    # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-version", default=None,
                    help="dataset version to describe (default: config)")
    ap.add_argument("--results-version", default=None,
                    help="results directory to write into (default: config results_version)")
    args = ap.parse_args()
    config = load_ph_config()
    version = args.dataset_version or config["dataset_version"]
    results_version = args.results_version or config["results_version"]
    data = load_ph_dataset(version, ROOT)
    groups = config["macro_groups"]

    opt, prs = data.optimal, data.pairs
    phs = [float(r["best_ph"]) for r in opt]
    enzymes = {r.get("enzyme_id") for r in opt + prs} - {None}
    sequences = {r.get("enzyme_sequence") for r in opt + prs} - {None}

    def completeness(records):
        names = sorted({k for r in records for k in r.features
                        if k in data.schema["input_features"]})
        n = len(records)
        return {k: round(sum(1 for r in records if r.features.get(k) is not None) / n, 4)
                for k in names} if n else {}

    group_stats = {}
    for g in groups:
        rows = [r for r in opt if group_of(float(r["best_ph"]), [g])]
        lo = "[" if g.get("min_inclusive") else "("
        hi = "]" if g.get("max_inclusive", True) else ")"
        group_stats[g["name"]] = {
            "range": f"{lo}{g['min']}, {g['max']}{hi}",
            "n_records": len(rows),
            "share": round(len(rows) / len(opt), 4) if opt else 0.0,
            "n_papers": len({r.paper_id for r in rows}),
            "n_enzymes": len({r.get("enzyme_id") for r in rows} - {None}),
        }

    fold_stats = []
    try:
        splits = load_ph_splits(version, config["evaluation"]["split"], ROOT)
        for rep in splits["repeats"]:
            for f in rep["folds"]:
                tp = set(f["test_papers"])
                _, te_opt = partition(opt, tp)
                _, te_pair = partition(prs, tp)
                per_group = Counter(group_of(float(r["best_ph"]), groups) for r in te_opt)
                fold_stats.append({
                    "repeat": rep["repeat"], "fold": f["fold"],
                    "test_papers": f["n_test_papers"],
                    "test_optimal_records": len(te_opt),
                    "test_pairwise_records": len(te_pair),
                    "test_records_per_macro_group": {k: v for k, v in sorted(
                        per_group.items(), key=lambda kv: str(kv[0]))},
                })
    except FileNotFoundError:
        pass

    otypes = Counter(r.get("optimum_type") for r in opt if r.get("optimum_type"))
    stats: dict[str, Any] = {
        "task": "optimal_ph",
        "dataset_version": version,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "counts": {
            "optimal_ph_records": len(opt),
            "pairwise_comparison_records": len(prs),
            "independent_experiments_optimal": len({r.get("experiment_id") for r in opt} - {None}),
            "independent_experiments_pairwise": len({r.get("experiment_id") for r in prs} - {None}),
            "unique_papers_total": len(data.papers),
            "unique_papers_optimal": len({r.paper_id for r in opt}),
            "unique_papers_pairwise": len({r.paper_id for r in prs}),
            "papers_in_both_datasets": len({r.paper_id for r in opt} & {r.paper_id for r in prs}),
            "unique_enzymes": len(enzymes),
            "records_with_sequence": len(sequences),
            "polymer_types": len({r.get("polymer") for r in opt} - {None}),
        },
        "supplementary_evidence": {
            "pazy_assays": data.metadata.get("counts", {}).get("assay_records", 0),
            "in_temperature_overlap": None,   # filled below when the assay file is present
            "included_in_scoring": True,      # unlike the temperature task, PAZY pH
                                              # sweeps ARE scored here (flagged per row)
        },
        "note_on_counts": (
            "A pairwise record is one comparison, not one experiment: a sweep over five "
            "pH values yields ten comparisons from a single experiment. Compare "
            "independent_experiments_* rather than record counts when judging how much "
            "evidence the datasets hold."),
        "ph_distribution": {
            "min": min(phs), "max": max(phs),
            "mean": round(sum(phs) / len(phs), 2),
            "median": sorted(phs)[len(phs) // 2],
            "histogram_1ph": {str(k): v for k, v in sorted(
                Counter(int(round(p)) for p in phs).items())},
        },
        "macro_groups": group_stats,
        "polymer_distribution": {
            "optimal": dict(Counter(r.get("polymer") for r in opt).most_common()),
            "pairwise": dict(Counter(r.get("polymer") for r in prs).most_common()),
        },
        "label_source_distribution": dict(Counter(r.get("label_source") for r in opt)),
        "optimum_type_distribution": {
            **{k: v for k, v in sorted(otypes.items())},
            "near_tie": sum(1 for r in opt if r.get("near_tie")),
        },
        "feature_completeness": {
            "optimal": completeness(opt),
            "pairwise": completeness(prs),
        },
        "folds": fold_stats,
    }

    assay_path = ROOT / "data" / "dataset" / "ph" / version / "ph_assays.jsonl"
    if assay_path.exists():
        n = n_ov = 0
        for line in assay_path.open():
            r = json.loads(line)
            n += 1
            n_ov += bool(r.get("in_temperature_overlap"))
        stats["supplementary_evidence"]["in_temperature_overlap"] = n_ov
        stats["supplementary_evidence"]["pazy_assays"] = n

    out = ROOT / "results" / "ph" / results_version / "statistics.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(stats, indent=2))

    c = stats["counts"]
    print(f"pH dataset {version}")
    print(f"  {c['optimal_ph_records']:,} optimal records from "
          f"{c['unique_papers_optimal']} papers")
    print(f"  {c['pairwise_comparison_records']:,} comparisons from "
          f"{c['independent_experiments_pairwise']:,} experiments, "
          f"{c['unique_papers_pairwise']} papers")
    print(f"  {c['papers_in_both_datasets']} papers appear in both -> joint split required")
    print(f"  {c['records_with_sequence']:,} records carry a sequence")
    print("  macro groups:")
    for name, g in group_stats.items():
        print(f"    {name:16s} {g['range']:>16}  n={g['n_records']:>4} "
              f"({g['share']:>5.1%})  papers={g['n_papers']:>3}")
    print(f"wrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
