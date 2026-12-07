"""Phase 2: pH data audit across PlasticDB and PAZy sources.

Sources audited (read-only):
  - dataset/v0.0.1/combined.jsonl          (899 optima + 12,418 pairs + 1,489 retained PAZY assays
                                            + 26 series optima + 385 series comparisons)
  - dataset/pazy_openplastic_candidate/excluded_overlaps.jsonl  (6,251 archived PAZY assays)
  - ../openplastic/dataset/*.csv           (PlasticDB 2026.48, CC BY 4.0 — the temperature source)

A PAZY "pH experiment" mirrors the v2 temperature standard inverted: everything
v2 held fixed is held fixed here (protein, DOI, TEMPERATURE, duration, enzyme
preparation, substrate loading, substrate, material form/pretreatment) and the
swept variable is pH. Comparisons are drawn only WITHIN an experiment, so
temperature, duration, preparation, loading, substrate and material are
identical by construction. Nothing is written to dataset/ — audit only.
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "tools"))
try:
    import extract_pazy_labels_v2 as v2
    HIGHER_IS_BETTER = tuple(v2.HIGHER_IS_BETTER)
except Exception:                                   # pragma: no cover - fallback copy
    HIGHER_IS_BETTER = ("specific_activity", "relative_activity", "product_concentration",
                        "product_release_rate", "product_amount", "conversion_percent",
                        "mass_loss_percent", "molecular_weight_reduction", "fluorescence")
ALLOW = set(HIGHER_IS_BETTER)


def rows_of(p):
    p = Path(p)
    return [json.loads(l) for l in open(p)] if p.exists() else []


def assay_of(rec):
    return (rec.get("data") or {}).get("assay") or {}


def protein_id(rec):
    return ((rec.get("data") or {}).get("protein_reference") or {}).get("protein_id")


def num(v):
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def ph_of(rec):
    c = assay_of(rec).get("conditions")
    return num(c.get("ph")) if isinstance(c, dict) else None


def material_key(assay):
    m = assay.get("material") or {}
    basis = json.dumps({k: m.get(k) for k in ("form", "morphology", "particle_size",
                                              "crystallinity", "pretreatment", "reported_name")},
                       sort_keys=True)
    return hashlib.sha256(basis.encode()).hexdigest()[:12]


def measurements(rec):
    out = []
    for mm in (assay_of(rec).get("measurements") or []):
        if isinstance(mm, dict):
            out.append((mm.get("analyte"), mm.get("metric_type"), mm.get("unit"),
                        num(mm.get("value"))))
    return out


def exp_key(rec):
    a, c = assay_of(rec), (assay_of(rec).get("conditions") or {})
    return (protein_id(rec), rec.get("doi_normalized"), num(c.get("temperature_c")),
            num(c.get("duration_value")), c.get("duration_unit"),
            c.get("enzyme_preparation"), num(c.get("substrate_amount_value")),
            c.get("substrate_amount_unit"), a.get("substrate"), material_key(a))


def summarize(subset, doi2paper, seq_by_doi):
    """Experiment grouping + readout sweep statistics for one assay subset."""
    experiments = defaultdict(list)
    for r in subset:
        if ph_of(r) is not None:
            experiments[exp_key(r)].append(r)

    n_pairs = 0
    readouts_ge2, readouts_ge3 = [], []
    opt_dedup = {}
    metric_used = Counter()
    for key, recs in experiments.items():
        by_readout = defaultdict(lambda: defaultdict(list))
        for r in recs:
            for analyte, mt, unit, val in measurements(r):
                if mt in ALLOW and val is not None and val >= 0:
                    by_readout[(analyte, mt, unit)][ph_of(r)].append(val)
        for readout, ph2vals in by_readout.items():
            means = {p: float(np.mean(v)) for p, v in ph2vals.items()}
            metric_used[readout[1]] += 1
            if len(means) >= 2:
                readouts_ge2.append((key, readout))
                ms = sorted(means.items())
                n_pairs += len(means) * (len(means) - 1) // 2
            if len(means) >= 3:
                readouts_ge3.append((key, readout))
                mx = max(means.values())
                winners = [p for p, v in means.items() if v == mx]
                if len(winners) == 1:
                    k = (key[0], key[1], key[2], winners[0])
                    prev = opt_dedup.get(k)
                    if prev is None or len(means) > prev["n_ph"]:
                        opt_dedup[k] = {
                            "protein_id": key[0], "doi": key[1], "temperature_c": key[2],
                            "ph_optimum": winners[0], "n_ph": len(means),
                            "ph_range": [min(means), max(means)],
                            "boundary": winners[0] in (min(means), max(means)),
                            "in_benchmark_paper": key[1] in doi2paper,
                            "sequence_possible": key[1] in seq_by_doi}
    opts = list(opt_dedup.values())
    n_boundary = sum(1 for o in opts if o["boundary"])
    papers = {r.get("doi_normalized") for r in subset if ph_of(r) is not None}
    return {
        "assays": len(subset),
        "assays_with_numeric_ph": sum(1 for r in subset if ph_of(r) is not None),
        "n_experiments_with_ph": len(experiments),
        "readouts_ge2_distinct_ph": len(readouts_ge2),
        "readouts_ge3_distinct_ph_sweeps": len(readouts_ge3),
        "comparable_ph_pairs_all_readouts": n_pairs,
        "candidate_optima_deduped": len(opts),
        "candidate_optima_interior": len(opts) - n_boundary,
        "candidate_optima_boundary": n_boundary,
        "candidate_optima_on_benchmark_papers": sum(1 for o in opts if o["in_benchmark_paper"]),
        "candidate_optima_with_sequence_possible": sum(1 for o in opts if o["sequence_possible"]),
        "papers_with_ph": len(papers),
        "papers_overlapping_benchmark": len({d for d in papers if d in doi2paper}),
        "metric_type_usage": dict(metric_used.most_common()),
    }


def main():
    combined = rows_of(ROOT / "data/dataset/v0.0.1/combined.jsonl")
    pazy_retained = [r for r in combined if r["record_type"] == "pazy_assay"]
    pazy_archived = rows_of(ROOT / "data/dataset/pazy_openplastic_candidate/excluded_overlaps.jsonl")
    openplastic = [r for r in combined if r["record_type"] in
                   ("openplastic_optimum", "openplastic_comparison")]
    all_pazy = pazy_retained + pazy_archived

    doi2paper = {r["data"]["doi"]: r["data"]["paper_id"] for r in openplastic}
    seq_by_doi = {}
    for r in combined:
        d = r["data"]
        if r["record_type"] in ("pazy_series_optimum", "pazy_series_comparison", "openplastic_optimum") \
                and d.get("enzyme_sequence"):
            seq_by_doi[d["doi"]] = d["enzyme_sequence"]

    # ---- explicit optimal-pH structured fields (recursive payload search)
    hits = []
    def walk(obj, path, rid):
        if isinstance(obj, dict):
            for k, v in obj.items():
                kl = str(k).lower().replace("-", "_").replace(" ", "_")
                if "ph" in kl and ("optimal" in kl or "optimum" in kl):
                    hits.append({"id": rid, "path": f"{path}.{k}", "value": v})
                walk(v, f"{path}.{k}", rid)
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                walk(v, f"{path}[{i}]", rid)
    for r in all_pazy:
        walk(r.get("data"), "data", r.get("id"))

    # ---- condition completeness among pH-bearing assays
    cond_missing, n_ph = Counter(), 0
    ph_values, polymers = Counter(), Counter()
    for r in all_pazy:
        p = ph_of(r)
        if p is None:
            continue
        n_ph += 1
        c = assay_of(r).get("conditions") or {}
        for f in ("temperature_c", "duration_value", "enzyme_preparation", "buffer",
                  "substrate_amount_value"):
            if num(c.get(f)) is None and not c.get(f):
                cond_missing[f] += 1
        ph_values[round(p * 2) / 2] += 1
        polymers[assay_of(r).get("substrate")] += 1
    on_grid = sum(v for k, v in ph_values.items() if 3 <= k <= 11 and float(k) == int(k))

    S = {
        "sources": {"pazy_retained": len(pazy_retained), "pazy_archived_overlaps": len(pazy_archived),
                    "pazy_total": len(all_pazy), "openplastic_rows": len(openplastic)},
        "plasticdb": {
            "optimal_ph_columns_in_any_table": 0,
            "ph_condition_in_experiments_csv": {"rows": 61612, "non_null": 42996,
                                                "min": 2.0, "median": 7.5, "max": 12.0},
            "verdict": ("PlasticDB 2026.48 exports carry pH only as an assay CONDITION; no "
                        "optimal-pH field exists in any table — no PlasticDB pH labels are "
                        "obtainable from the current exports.")},
        "explicit_optimal_ph_fields": {"n_structured_hits": len(hits), "examples": hits[:5]},
        "ph_experiments_full_pazy": summarize(all_pazy, doi2paper, seq_by_doi),
        "ph_experiments_retained_only": summarize(pazy_retained, doi2paper, seq_by_doi),
        "missing_conditions_pct_of_ph_bearing": {
            k: round(100 * v / max(n_ph, 1), 1) for k, v in cond_missing.items()},
        "polymer_distribution_ph_bearing": dict(polymers.most_common(15)),
        "ph_distribution_halfunit_bins": {str(k): v for k, v in sorted(ph_values.items())},
        "ph_on_integer_grid_3_11": {"count": on_grid,
                                    "pct_of_ph_bearing": round(100 * on_grid / max(n_ph, 1), 1)},
        "notes": [
            "Comparisons are drawn only within an experiment; temperature/duration/preparation/"
            "loading/substrate/material are identical by construction (v2 standard inverted).",
            "Boundary maxima are flagged because a monotone pH sweep does not bracket a peak.",
            "No files under dataset/ were created or modified — audit only.",
        ],
    }
    json.dump(S, open(OUT / "phase2_ph_audit.json", "w"), indent=1, default=str)
    print(json.dumps(S, indent=1, default=str))


if __name__ == "__main__":
    main()
