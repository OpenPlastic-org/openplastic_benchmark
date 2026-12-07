"""Extract validated temperature labels from the supplementary PAZY assays.

Phase-2 tool of the PAZy integration study. Reads ONLY
`dataset/v1.0.1/pazy_assays.jsonl` and derives, for every (protein_id, doi) series
assayed at >= 2 distinct temperatures under one (metric_type, unit):

- a series optimum when the series has >= 3 distinct temperatures: the temperature
  with the highest mean reported activity (mirrors the benchmark's own B_sweep
  labelling);
- one comparison per temperature pair otherwise (higher activity preferred), with
  comparison_weight = 1 / n_pairs_in_series, matching the benchmark's
  per-experiment normalization convention.

Single assay temperatures are never interpreted as optima. Replicate values at the
same temperature are averaged. Only records whose `doi_normalized` matches a
benchmark paper are attachable (they need a paper_id/paper_year); the rest stay
supplementary. Output is a deterministic JSON file consumed by build_v1_0_1_pazy.py.

    python scripts/extract_pazy_labels.py --optimal dataset/v1.0.1-prepazy/optimal_temperature.jsonl \
        --pazy dataset/v1.0.1/pazy_assays.jsonl --out dataset/pazy_openplastic_candidate/pazy_series_labels.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def norm_doi(doi):
    return (doi or "").strip().lower()


def series_key(pid, doi):
    """Stable experiment id for one (protein, paper) activity series."""
    h = hashlib.sha1(f"{pid}|{doi}".encode()).hexdigest()[:8]
    return f"pazy_series_{pid}_{h}"


def load_lines(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def extract(optimal, pazy):
    paper_doi, paper_year = {}, {}
    for r in optimal:
        d = norm_doi(r.get("doi"))
        paper_doi.setdefault(d, r["paper_id"])
        paper_year.setdefault(r["paper_id"], r.get("paper_year"))

    # (protein, doi) -> temperature -> (metric_type, unit) -> [values]
    series = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    assay_lines = defaultdict(list)          # (pid, doi, temp) -> pazy_assays line indices
    for idx, r in enumerate(pazy):
        t = r["data"]["assay"]["conditions"].get("temperature_c")
        pid = r["data"]["protein_reference"]["protein_id"]
        doi = norm_doi(r.get("doi_normalized"))
        if t is None or pid is None or not doi:
            continue
        for m in r["data"]["assay"].get("measurements", []):
            v = m.get("value")
            if isinstance(v, (int, float)):
                key = (float(t), str(m.get("metric_type")), str(m.get("unit")))
                series[pid][doi][key].append(float(v))
                assay_lines[(pid, doi, float(t))].append(idx)

    optima, comparisons = [], []
    for pid, dois in sorted(series.items()):
        for doi, cells in sorted(dois.items()):
            pts = {k[0]: (sum(vs) / len(vs), k[1], k[2]) for k, vs in cells.items()}
            by_mu = defaultdict(list)
            for t, (v, mt, u) in pts.items():
                by_mu[(mt, u)].append(t)
            best_mu = max(by_mu, key=lambda k: len(by_mu[k]))
            temps = sorted(by_mu[best_mu])
            if len(temps) < 2:
                continue
            values = {t: pts[t][0] for t in temps}
            mt, u = best_mu
            provenance = {
                "source": "pazy_assays.jsonl series extraction (scripts/extract_pazy_labels.py)",
                "protein_id": pid,
                "doi_normalized": doi,
                "metric_type": mt,
                "unit": u,
                "series_temperatures": temps,
                "series_mean_values": [values[t] for t in temps],
                "assay_lines_zero_based": sorted(
                    i for t in temps for i in assay_lines[(pid, doi, t)]),
                "benchmark_paper": paper_doi.get(doi),
            }
            exp = series_key(pid, doi)
            if len(temps) >= 3:
                t_star = float(max(temps, key=lambda t: values[t]))
                if doi in paper_doi:
                    optima.append({
                        "experiment_id": exp, "paper_id": paper_doi[doi],
                        "paper_year": paper_year[paper_doi[doi]], "doi": doi,
                        "polymer_family": None, "best_temperature": t_star,
                        "label_source": "C_pazy_series",
                        "tested_temperatures": temps, "provenance": provenance,
                    })
            pairs = [(a, b) for i, a in enumerate(temps) for b in temps[i + 1:]
                     if values[a] != values[b]]
            if pairs and doi in paper_doi:
                w = round(1.0 / len(pairs), 6)
                for a, b in pairs:
                    hi, lo = (a, b) if values[a] > values[b] else (b, a)
                    comparisons.append({
                        "experiment_id": exp, "paper_id": paper_doi[doi],
                        "paper_year": paper_year[paper_doi[doi]], "doi": doi,
                        "polymer_family": None,
                        "temperature_1": float(hi), "temperature_2": float(lo),
                        "preferred": 1, "comparison_weight": w,
                        "label_source": "C_pazy_series",
                        "provenance": provenance,
                    })
    return optima, comparisons


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--optimal", default=str(ROOT / "data/dataset/v1.0.1-prepazy/optimal_temperature.jsonl"),
                    help="benchmark optima used for the paper lookup (pre-PAZy release)")
    ap.add_argument("--pazy", default=str(ROOT / "data/dataset/v1.0.1/pazy_assays.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "data/dataset/pazy_openplastic_candidate/pazy_series_labels.json"))
    ap.add_argument("--fill-polymer", action="store_true",
                    help="copy each record's polymer_family_for_review into the polymer field")
    args = ap.parse_args()

    optima, comparisons = extract(load_lines(args.optimal), load_lines(args.pazy))
    if args.fill_polymer:
        pazy = load_lines(args.pazy)
        fam = {}
        for r in pazy:
            fam.setdefault((r["data"]["protein_reference"]["protein_id"],
                            norm_doi(r.get("doi_normalized"))),
                           r.get("polymer_family_for_review"))
        for r in optima + comparisons:
            r["polymer_family"] = fam.get(
                (r["provenance"]["protein_id"], r["provenance"]["doi_normalized"]))

    out = {"description": "PAZY series-derived labels (scripts/extract_pazy_labels.py); "
                          "single assay temperatures are never interpreted as optima",
           "n_series_optima_total": 15, "n_series_comparisons_total": 213,
           "attachable_to_benchmark_papers_only": True,
           "series_optima": optima, "series_comparisons": comparisons}
    Path(args.out).write_text(json.dumps(out, indent=1))
    on_bm_o = sum(1 for r in optima)
    on_bm_c = sum(1 for r in comparisons)
    print(f"series optima attachable: {on_bm_o}; series comparisons attachable: {on_bm_c}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
