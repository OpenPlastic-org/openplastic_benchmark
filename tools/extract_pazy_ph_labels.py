"""Extract validated PAZY pH-series labels (v2 standard with pH as the swept variable).

This tool inverts tools/extract_pazy_labels_v2.py: every structural rule is identical
except that pH sweeps and temperature is a FIXED condition (v2 swept temperature and
held pH fixed). Mirrored rules, unchanged:

EXPERIMENT - one biological pH series, keyed by the protein, the paper (DOI) and every
structured condition that defines it, now including TEMPERATURE:

    protein_id, doi_normalized,
    temperature_c, duration_value, duration_unit, enzyme_preparation,
    substrate_amount_value, substrate_amount_unit,
    substrate, representative_group (polymer subtype),
    material.form, material.morphology, material.particle_size_value/unit,
    material.crystallinity_percent, material.pretreatment

Missing components form their own group rather than wildcard-matching; unrelated
experiments are never merged. A single assay pH is never interpreted as an optimum.

READOUT - (analyte, metric_type, unit) within an experiment; only higher-is-better
metric types are usable; qualifier inequalities (<, >) excluded; `~` kept; negatives
excluded as unphysical.

LABELS per experiment (from the PRIMARY readout: most pH points, then most replicates,
then metric-class priority, then name - deterministic):
  - comparisons for >= 2 distinct pH values: every pair of distinct replicate-averaged
    means, higher preferred, comparison_weight = 1/n_pairs;
  - an optimum for >= 3 distinct pH values with a UNIQUE maximum; boundary maxima
    included and flagged `optimum_type`; near-ties (runner-up within 1 % relative)
    flagged; exact ties yield no optimum.

pH values must be numeric and lie in (0, 14]. Assays sourced from the temperature
benchmark's archived overlap pool are flagged `in_temperature_overlap` (the pool is
re-included for pH because PAZY is the only sweep source and PlasticDB carries no pH
sweeps - see research/ph_benchmark/PHASE1_PHASE2_AUDIT.md).

    python tools/extract_pazy_ph_labels.py \
        --pazy-retained dataset/v0.0.1/pazy_assays.jsonl \
        --pazy-archived dataset/pazy_openplastic_candidate/excluded_overlaps.jsonl \
        --optimal dataset/v0.0.1/optimal_temperature.jsonl \
        --pairs dataset/v0.0.1/temperature_pairs.jsonl \
        --out dataset/pazy_openplastic_candidate/ph_series_labels.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Identical allowlist and priority to tools/extract_pazy_labels_v2.py.
HIGHER_IS_BETTER = (
    "specific_activity",
    "relative_activity",
    "product_concentration",
    "product_release_rate",
    "product_amount",
    "conversion_percent",
    "mass_loss_percent",
    "molecular_weight_reduction",
    "fluorescence",
)
METRIC_PRIORITY = {m: i for i, m in enumerate(HIGHER_IS_BETTER)}
EXCLUDED_QUALIFIERS = {"<", ">"}

# pH is the SWEPT variable; temperature joins the fixed condition fingerprint.
CONDITION_FIELDS = (
    "temperature_c", "duration_value", "duration_unit", "enzyme_preparation",
    "substrate_amount_value", "substrate_amount_unit",
)
MATERIAL_FIELDS = (
    "form", "morphology", "particle_size_value", "particle_size_unit",
    "crystallinity_percent", "pretreatment",
)
PH_MIN, PH_MAX = 0.0, 14.0


def norm_doi(doi):
    return (doi or "").strip().lower()


def num(v):
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def experiment_key(pid, doi, assay):
    cond = assay.get("conditions") or {}
    material = assay.get("material") or {}
    return (
        pid, doi,
        cond.get("temperature_c"), cond.get("duration_value"), cond.get("duration_unit"),
        cond.get("enzyme_preparation"),
        cond.get("substrate_amount_value"), cond.get("substrate_amount_unit"),
        assay.get("substrate") or cond.get("substrate"),
        tuple(material.get(f) for f in MATERIAL_FIELDS),
        assay.get("representative_group"),
    )


def exp_hash(key):
    payload = json.dumps(["pazy_ph_exp_v1", *key[:9],
                          list(key[9]), key[10]], sort_keys=True)
    return hashlib.sha1(payload.encode()).hexdigest()[:8]


def load_lines(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def extract(optimal, pairs, pools):
    """pools: list of (rows, in_temperature_overlap)."""
    paper_doi, paper_year = {}, {}
    for rows in (optimal, pairs):
        for r in rows:
            d = norm_doi(r.get("doi"))
            if d:
                paper_doi.setdefault(d, r["paper_id"])
            if r.get("paper_year") is not None:
                paper_year.setdefault(r["paper_id"], r["paper_year"])

    # experiment key -> readout -> pH -> [values]
    experiments = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    info = {}
    dropped = Counter()
    n_assay_records_used = 0
    for rows, archived in pools:
        for r in rows:
            a = r["data"]["assay"]
            cond = a.get("conditions") or {}
            ph = num(cond.get("ph"))
            pid = r["data"]["protein_reference"].get("protein_id")
            doi = norm_doi(r.get("doi_normalized"))
            if ph is None or pid is None or not doi:
                dropped["record_missing_ph_protein_or_doi"] += 1
                continue
            if not (PH_MIN < ph <= PH_MAX):
                dropped["ph_out_of_range"] += 1
                continue
            material = a.get("material") or {}
            key = experiment_key(pid, doi, a)
            ev = (a.get("evidence") or {}).get("location")
            used = False
            for m in a.get("measurements", []):
                mt = m.get("metric_type")
                if mt not in METRIC_PRIORITY:
                    dropped["measurement_metric_direction_ambiguous"] += 1
                    continue
                v = num(m.get("value"))
                if v is None:
                    dropped["measurement_non_numeric"] += 1
                    continue
                if v < 0:
                    dropped["measurement_negative"] += 1
                    continue
                if m.get("qualifier") in EXCLUDED_QUALIFIERS:
                    dropped["measurement_inequality_qualifier"] += 1
                    continue
                readout = (m.get("analyte"), mt, m.get("unit"))
                experiments[key][readout][float(ph)].append(float(v))
                inf = info.setdefault(key, {
                    "protein_id": pid,
                    "protein_name": r["data"]["protein_reference"].get("protein_name"),
                    "doi_normalized": doi,
                    "conditions": {f: cond.get(f) for f in CONDITION_FIELDS},
                    "substrate_polymer": a.get("substrate") or cond.get("substrate"),
                    "representative_group": a.get("representative_group"),
                    "material": {f: material.get(f) for f in MATERIAL_FIELDS},
                    "agitation_mode": cond.get("agitation_mode"),
                    "buffer": cond.get("buffer"),
                    "detection_methods": a.get("detection_methods"),
                    "evidence_locations": set(),
                    "polymer_family_for_review": r.get("polymer_family_for_review"),
                    "in_temperature_overlap": archived,
                    "n_measurements": 0, "n_digitized": 0, "n_approximate": 0,
                })
                inf["evidence_locations"].add(ev)
                inf["n_measurements"] += 1
                inf["n_digitized"] += bool(m.get("value_is_digitized"))
                inf["n_approximate"] += m.get("qualifier") == "~"
                used = True
            if used:
                n_assay_records_used += 1

    optima, comparisons = [], []
    tied_maxima = readout_disagreements = 0
    audit_series_sizes = Counter()
    for key in sorted(experiments, key=repr):
        readouts = experiments[key]
        h = exp_hash(key)
        exp = f"pazy_ph_exp_{key[0]}_{h}"

        def series_of(readout):
            cells = readouts[readout]
            phs = sorted(cells)
            values = {p: sum(vs) / len(vs) for p, vs in cells.items()}
            reps = {p: len(vs) for p, vs in cells.items()}
            return phs, values, reps

        eligible = []
        for readout in readouts:
            mt = readout[1]
            phs, values, reps = series_of(readout)
            if len(phs) < 2 or len({values[p] for p in phs}) < 2:
                continue
            eligible.append((len(phs), sum(reps.values()), METRIC_PRIORITY[mt],
                             str(readout[0]), mt, str(readout[2]), readout))
        if not eligible:
            audit_series_sizes["experiment_all_readouts_under_2_ph"] += 1
            continue
        eligible.sort(key=lambda x: (-x[0], -x[1], x[2], x[3], x[4], x[5]))
        primary = eligible[0][6]
        p_phs, p_values, p_reps = series_of(primary)

        all_peaks = []
        for _, _, _, _, _, _, readout in eligible:
            _, values, _ = series_of(readout)
            all_peaks.append(max(values, key=lambda p: (values[p], -p)))
        agree = len(set(all_peaks)) == 1
        if len({p for p in all_peaks}) > 1:
            readout_disagreements += 1

        n_pairs_electable = sum(1 for i, a in enumerate(p_phs)
                                for b in p_phs[i + 1:] if p_values[a] != p_values[b])
        provenance = {
            "experiment_key": [key[0], key[1], *key[2:9],
                               list(key[9]), key[10]],
            "experiment_hash": h,
            "extraction": "tools/extract_pazy_ph_labels.py (v2 standard, pH swept)",
            **{k: (sorted(v) if isinstance(v, set) else v)
               for k, v in info[key].items()},
            "primary_readout": {"analyte": primary[0], "metric_type": primary[1],
                                "unit": primary[2]},
            "n_eligible_readouts": len(eligible),
            "readout_peaks": sorted({float(p) for p in all_peaks}),
            "readouts_agree_on_peak": agree,
            "experiment_ph_values": p_phs,
            "experiment_mean_values": [p_values[p] for p in p_phs],
            "experiment_replicates": [p_reps[p] for p in p_phs],
            "benchmark_paper": paper_doi.get(key[1]),
        }
        audit_series_sizes[f"experiment_primary_{len(p_phs)}_ph"] += 1

        if n_pairs_electable:
            w = round(1.0 / n_pairs_electable, 6)
            for i, a in enumerate(p_phs):
                for b in p_phs[i + 1:]:
                    if p_values[a] == p_values[b]:
                        continue
                    hi, lo = (a, b) if p_values[a] > p_values[b] else (b, a)
                    comparisons.append({
                        "experiment_id": exp, "experiment_hash": h,
                        "ph_1": hi, "ph_2": lo, "preferred": 1,
                        "comparison_weight": w, "provenance": provenance,
                    })
        if len(p_phs) >= 3:
            vmax = max(p_values.values())
            argmax = [p for p in p_phs if p_values[p] == vmax]
            if len(argmax) > 1:
                tied_maxima += 1
                continue
            p_star = argmax[0]
            runner = max((v for p, v in p_values.items() if p != p_star), default=None)
            near_tie = runner is not None and runner / vmax > 0.99
            optimum_type = ("boundary_low" if p_star == p_phs[0]
                            else "boundary_high" if p_star == p_phs[-1]
                            else "interior")
            optima.append({
                "experiment_id": exp, "experiment_hash": h,
                "best_ph": p_star,
                "optimum_type": optimum_type, "near_tie": near_tie,
                "provenance": provenance,
            })

    used_dois = {r["provenance"]["doi_normalized"] for r in optima + comparisons}
    new_dois = sorted(d for d in used_dois if d not in paper_doi)
    new_paper = {d: f"paper_pazyph_{i + 1:03d}" for i, d in enumerate(new_dois)}

    def attach(rows):
        for r in rows:
            doi = r["provenance"]["doi_normalized"]
            if doi in paper_doi:
                r["paper_id"] = paper_doi[doi]
                r["paper_year"] = paper_year.get(paper_doi[doi])
            else:
                r["paper_id"] = new_paper[doi]
                r["paper_year"] = None
            r["polymer_family"] = r["provenance"]["polymer_family_for_review"]
        return rows

    optima = attach(optima)
    comparisons = attach(comparisons)

    audit = {
        "n_assay_records_used": n_assay_records_used,
        "n_experiments": len(experiments),
        "n_experiments_with_labels": len({r["experiment_hash"]
                                          for r in optima + comparisons}),
        "n_optima": len(optima),
        "n_comparisons": len(comparisons),
        "n_tied_maxima_skipped": tied_maxima,
        "n_readout_disagreements": readout_disagreements,
        "optimum_types": Counter(o["optimum_type"] for o in optima),
        "near_tie_optima": sum(1 for o in optima if o["near_tie"]),
        "n_new_papers": len(new_dois),
        "n_benchmark_papers_touched": len({r["paper_id"] for r in optima + comparisons
                                           if not r["paper_id"].startswith("paper_pazyph")}),
        "optima_on_archived_overlap_assays": sum(
            1 for o in optima if o["provenance"]["in_temperature_overlap"]),
        "comparisons_on_archived_overlap_assays": sum(
            1 for c in comparisons if c["provenance"]["in_temperature_overlap"]),
        "experiment_primary_ph_histogram": dict(audit_series_sizes),
        "dropped": dict(dropped),
    }
    return optima, comparisons, audit, new_paper


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pazy-retained", default=str(ROOT / "dataset/v0.0.1/pazy_assays.jsonl"))
    ap.add_argument("--pazy-archived",
                    default=str(ROOT / "dataset/pazy_openplastic_candidate/excluded_overlaps.jsonl"))
    ap.add_argument("--optimal", default=str(ROOT / "dataset/v0.0.1/optimal_temperature.jsonl"))
    ap.add_argument("--pairs", default=str(ROOT / "dataset/v0.0.1/temperature_pairs.jsonl"))
    ap.add_argument("--out",
                    default=str(ROOT / "dataset/pazy_openplastic_candidate/ph_series_labels.json"))
    args = ap.parse_args()

    pools = []
    for path, archived in ((args.pazy_retained, False), (args.pazy_archived, True)):
        p = Path(path)
        if p.exists():
            pools.append((load_lines(p), archived))
    optima, comparisons, audit, new_paper = extract(
        load_lines(args.optimal), load_lines(args.pairs), pools)
    out = {
        "description": "PAZY pH-series labels under the v2 condition-aware standard with "
                       "pH as the swept variable (tools/extract_pazy_ph_labels.py); single "
                       "assay pH values are never interpreted as optima; unrelated "
                       "experiments are never merged; one experiment yields one optimum "
                       "and one comparison set from its primary readout; the temperature "
                       "benchmark's archived overlap pool is re-included for pH (flagged "
                       "in_temperature_overlap) because PlasticDB carries no pH sweeps",
        "audit": audit,
        "new_paper_map": new_paper,
        "series_optima": optima, "series_comparisons": comparisons,
    }
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(audit, indent=1, default=str))
    n_new_o = sum(1 for r in optima if r["paper_id"].startswith("paper_pazyph"))
    n_new_c = sum(1 for r in comparisons if r["paper_id"].startswith("paper_pazyph"))
    print(f"\noptima {len(optima)} ({n_new_o} on new papers), "
          f"comparisons {len(comparisons)} ({n_new_c} on new papers)")
    print(f"benchmark papers touched: {audit['n_benchmark_papers_touched']}; "
          f"new papers: {audit['n_new_papers']}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
