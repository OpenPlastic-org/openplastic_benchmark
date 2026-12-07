"""Describe a dataset version: counts, distributions, completeness, fold composition.

    python scripts/make_statistics.py --version v1.0   ->  results/<version>/statistics.json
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

from benchmark.dataset import load_dataset          # noqa: E402
from benchmark.metrics import group_of              # noqa: E402
from benchmark.scoring import load_config           # noqa: E402
from benchmark.splits import load_splits, partition  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default=None)
    args = ap.parse_args()
    config = load_config()
    version = args.version or config["dataset_version"]
    data = load_dataset(version, ROOT)
    groups = config["macro_groups"]

    opt, prs = data.optimal, data.pairs
    temps = [float(r["best_temperature"]) for r in opt]
    enzymes = {r.get("enzyme_id") for r in opt + prs} - {None}

    # Completeness, computed separately per dataset: a feature can be well populated in
    # one and sparse in the other.
    def completeness(records):
        names = sorted({k for r in records for k in r.features})
        n = len(records)
        return {k: round(sum(1 for r in records if r.features.get(k) is not None) / n, 4)
                for k in names} if n else {}

    group_stats = {}
    for g in groups:
        rows = [r for r in opt if group_of(float(r["best_temperature"]), [g])]
        group_stats[g["name"]] = {
            "range": f"({g['min']}, {g['max']}]",
            "n_records": len(rows),
            "share": round(len(rows) / len(opt), 4) if opt else 0.0,
            "n_papers": len({r.paper_id for r in rows}),
            "n_enzymes": len({r.get("enzyme_id") for r in rows} - {None}),
        }

    fold_stats = []
    try:
        splits = load_splits(version, config["evaluation"]["split"], ROOT)
        for rep in splits["repeats"]:
            for f in rep["folds"]:
                tp = set(f["test_papers"])
                _, te_opt = partition(opt, tp)
                _, te_pair = partition(prs, tp)
                per_group = Counter(
                    group_of(float(r["best_temperature"]), groups) for r in te_opt)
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

    stats: dict[str, Any] = {
        "dataset_version": version,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "counts": {
            "optimal_temperature_records": len(opt),
            "pairwise_comparison_records": len(prs),
            "independent_experiments_optimal": len({r.get("experiment_id") for r in opt} - {None}),
            "independent_experiments_pairwise": len({r.get("experiment_id") for r in prs} - {None}),
            "unique_papers_total": len(data.papers),
            "unique_papers_optimal": len({r.paper_id for r in opt}),
            "unique_papers_pairwise": len({r.paper_id for r in prs}),
            "papers_in_both_datasets": len({r.paper_id for r in opt} & {r.paper_id for r in prs}),
            "unique_enzymes": len(enzymes),
            "polymer_types": len({r.get("polymer") for r in opt} - {None}),
            "enzyme_polymer_combinations": len(
                {(r.get("enzyme_id"), r.get("polymer")) for r in opt}),
        },
        "supplementary_evidence": {
            "pazy_assays": data.metadata.get("counts", {}).get("pazy_supplementary_assays", 0),
            "combined_records": data.metadata.get("counts", {}).get("combined_evidence_records"),
            "included_in_scoring": False,
        },
        "note_on_counts": (
            "A pairwise record is one comparison, not one experiment: a sweep over five "
            "temperatures yields ten comparisons from a single experiment. Compare "
            "independent_experiments_* rather than record counts when judging how much "
            "evidence the datasets hold."),
        "temperature_distribution": {
            "min": min(temps), "max": max(temps),
            "mean": round(sum(temps) / len(temps), 2),
            "median": sorted(temps)[len(temps) // 2],
            "histogram_10c": {str(k): v for k, v in sorted(
                Counter(int(round(t / 10.0) * 10) for t in temps).items())},
        },
        "macro_groups": group_stats,
        "polymer_distribution": {
            "optimal": dict(Counter(r.get("polymer") for r in opt).most_common()),
            "pairwise": dict(Counter(r.get("polymer") for r in prs).most_common()),
        },
        "label_source_distribution": dict(Counter(r.get("label_source") for r in opt)),
        "feature_completeness": {
            "optimal": completeness(opt),
            "pairwise": completeness(prs),
        },
        "folds": fold_stats,
    }
    out = ROOT / "results" / version / "statistics.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(stats, indent=2))

    c = stats["counts"]
    print(f"dataset {version}")
    print(f"  {c['optimal_temperature_records']:,} optimal records from "
          f"{c['unique_papers_optimal']} papers")
    print(f"  {c['pairwise_comparison_records']:,} comparisons from "
          f"{c['independent_experiments_pairwise']:,} experiments, "
          f"{c['unique_papers_pairwise']} papers")
    print(f"  {c['papers_in_both_datasets']} papers appear in both -> joint split required")
    print(f"  {c['unique_enzymes']:,} enzymes, {c['polymer_types']} polymers")
    print("  macro groups:")
    for name, g in group_stats.items():
        print(f"    {name:10s} {g['range']:>18}  n={g['n_records']:>4} "
              f"({g['share']:>5.1%})  papers={g['n_papers']:>3}")
    print(f"wrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
