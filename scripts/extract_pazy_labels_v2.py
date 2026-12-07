"""Extract validated PAZY temperature-series labels (v2, condition-aware standard).

v2 replaces the v1 grouping (protein_id, doi, metric_type, unit) with an
explicit two-level standard:

EXPERIMENT - one biological temperature series, keyed by the protein, the paper
(DOI) and every structured condition that defines the experiment:

    protein_id, doi_normalized,
    ph, duration_value, duration_unit, enzyme_preparation,
    substrate_amount_value, substrate_amount_unit,
    substrate, representative_group (polymer subtype),
    material.form, material.morphology, material.particle_size_value/unit,
    material.crystallinity_percent, material.pretreatment

Missing components form their own group rather than wildcard-matching: unrelated
experiments are never merged merely because protein, DOI, metric and unit agree.
The v1 grouping provably merged unrelated experiments (67 of 320 numeric series
mixed condition fingerprints; 132 of 340 mixed analytes or substrates), which
manufactured false boundary maxima; v2 splits them. Conversely, one experiment
measured through several readouts (co-products such as MHET/TPA/total, or mass
loss alongside product concentration) is one experiment, not several.

READOUT - (analyte, metric_type, unit) within an experiment. Only readouts whose
metric_type is in an explicit higher-is-better allowlist are usable (activity or
degradation-product readouts); `other` metrics (surface tension, Mn, dOD rates,
...) have ambiguous direction and are excluded. Qualifier inequalities (<, >)
cannot be ranked and are excluded; `~` (approximate) values are kept and counted.
Negative values are excluded as unphysical.

LABELS per experiment (from the PRIMARY readout: most temperatures, then most
replicates, then metric-class priority, then name - deterministic):
  - comparisons for >= 2 distinct temperatures: every pair of distinct replicate-
    averaged means, higher preferred, comparison_weight = 1/n_pairs (the
    benchmark's per-experiment normalization);
  - an optimum for >= 3 distinct temperatures with a UNIQUE maximum (exact
    equality of means). Boundary maxima are included and flagged `optimum_type`
    (the standard already applied by v1.0.1); a near-tie (runner-up within 1 %
    relative) is flagged, not dropped; an exact tie yields no optimum.
  - all secondary readouts are recorded in the provenance with their peaks and
    whether they agree with the primary peak; they do not double the labels.

Only DOI-backed experiments produce labels. The DOI->paper universe is taken from
BOTH label files of the base corpus (a DOI may belong to a pairs-only paper), so
benchmark papers always reuse their existing paper_id/paper_year; every other DOI
becomes a new paper `paper_pazy_NNN` in sorted-DOI order (paper_year is
unavailable in the PAZY export and left null - a documented limitation;
paper_year is not a model feature).

    python scripts/extract_pazy_labels_v2.py \
        --optimal dataset/v1.0.1-prepazy/optimal_temperature.jsonl \
        --pairs dataset/v1.0.1-prepazy/temperature_pairs.jsonl \
        --pazy dataset/v1.0.1/pazy_assays.jsonl \
        --out dataset/pazy_openplastic_candidate/pazy_series_labels_v2.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Metric types whose numeric readout provably increases with activity/degradation,
# in priority order for primary-readout election (direct activity readouts first).
HIGHER_IS_BETTER = (
    "specific_activity",           # U/mg and molar equivalents
    "relative_activity",           # % of reference, monotone in activity
    "product_concentration",       # mM / mg/L / uM
    "product_release_rate",        # mM/h, mg/L/h
    "product_amount",              # umol / mol per mol enzyme
    "conversion_percent",          # %
    "mass_loss_percent",           # %
    "molecular_weight_reduction",  # extent of chain scission
    "fluorescence",                # arbitrary units; product-coupled readout
)
METRIC_PRIORITY = {m: i for i, m in enumerate(HIGHER_IS_BETTER)}
EXCLUDED_QUALIFIERS = {"<", ">"}

CONDITION_FIELDS = (
    "ph", "duration_value", "duration_unit", "enzyme_preparation",
    "substrate_amount_value", "substrate_amount_unit",
)

MATERIAL_FIELDS = (
    "form", "morphology", "particle_size_value", "particle_size_unit",
    "crystallinity_percent", "pretreatment",
)


def norm_doi(doi):
    return (doi or "").strip().lower()


def experiment_key(pid, doi, assay):
    cond = assay.get("conditions") or {}
    material = assay.get("material") or {}
    return (
        pid, doi,
        cond.get("ph"), cond.get("duration_value"), cond.get("duration_unit"),
        cond.get("enzyme_preparation"),
        cond.get("substrate_amount_value"), cond.get("substrate_amount_unit"),
        assay.get("substrate") or cond.get("substrate"),
        tuple(material.get(f) for f in MATERIAL_FIELDS),
        assay.get("representative_group"),
    )


def exp_hash(key):
    payload = json.dumps(["pazy_exp_v2", *key[:9],
                          list(key[9]), key[10]], sort_keys=True)
    return hashlib.sha1(payload.encode()).hexdigest()[:8]


def load_lines(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def extract(optimal, pairs, pazy):
    # Paper universe from BOTH label files: a DOI may belong to a pairs-only paper
    # (no optimal rows), and minting a second identity for it would split one paper
    # across CV folds - paper-level leakage.
    paper_doi, paper_year = {}, {}
    for rows in (optimal, pairs):
        for r in rows:
            d = norm_doi(r.get("doi"))
            if d:
                paper_doi.setdefault(d, r["paper_id"])
            if r.get("paper_year") is not None:
                paper_year.setdefault(r["paper_id"], r["paper_year"])

    # experiment key -> readout -> temperature -> [values]
    experiments = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    info = {}
    dropped = Counter()
    n_assay_records_used = 0
    for r in pazy:
        a = r["data"]["assay"]
        cond = a.get("conditions") or {}
        t = cond.get("temperature_c")
        pid = r["data"]["protein_reference"].get("protein_id")
        doi = norm_doi(r.get("doi_normalized"))
        if t is None or pid is None or not doi:
            dropped["record_missing_temperature_protein_or_doi"] += 1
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
            v = m.get("value")
            if not isinstance(v, (int, float)) or isinstance(v, bool):
                dropped["measurement_non_numeric"] += 1
                continue
            if v < 0:
                dropped["measurement_negative"] += 1
                continue
            if m.get("qualifier") in EXCLUDED_QUALIFIERS:
                dropped["measurement_inequality_qualifier"] += 1
                continue
            readout = (m.get("analyte"), mt, m.get("unit"))
            experiments[key][readout][float(t)].append(float(v))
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
        exp = f"pazy_exp_{key[0]}_{h}"

        def series_of(readout):
            cells = readouts[readout]
            temps = sorted(cells)
            values = {t: sum(vs) / len(vs) for t, vs in cells.items()}
            reps = {t: len(vs) for t, vs in cells.items()}
            return temps, values, reps

        # eligible readouts, then deterministic primary election
        eligible = []
        for readout in readouts:
            mt = readout[1]
            temps, values, reps = series_of(readout)
            if len(temps) < 2 or len({values[t] for t in temps}) < 2:
                continue
            eligible.append((len(temps), sum(reps.values()), METRIC_PRIORITY[mt],
                             str(readout[0]), mt, str(readout[2]), readout))
        if not eligible:
            audit_series_sizes["experiment_all_readouts_under_2_temps"] += 1
            continue
        eligible.sort(key=lambda x: (-x[0], -x[1], x[2], x[3], x[4], x[5]))
        primary = eligible[0][6]
        p_temps, p_values, p_reps = series_of(primary)

        all_peaks = []
        for _, _, _, _, _, _, readout in eligible:
            _, values, _ = series_of(readout)
            all_peaks.append(max(values, key=lambda t: (values[t], -t)))
        agree = len(set(all_peaks)) == 1
        if len({p for p in all_peaks}) > 1:
            readout_disagreements += 1

        n_pairs_electable = sum(1 for i, a in enumerate(p_temps)
                                for b in p_temps[i + 1:] if p_values[a] != p_values[b])
        provenance = {
            "experiment_key": [key[0], key[1], *key[2:9],
                               list(key[9]), key[10]],
            "experiment_hash": h,
            "extraction": "scripts/extract_pazy_labels_v2.py (v2 condition-aware standard)",
            **{k: (sorted(v) if isinstance(v, set) else v)
               for k, v in info[key].items()},
            "primary_readout": {"analyte": primary[0], "metric_type": primary[1],
                                "unit": primary[2]},
            "n_eligible_readouts": len(eligible),
            "readout_peaks": sorted({float(p) for p in all_peaks}),
            "readouts_agree_on_peak": agree,
            "experiment_temperatures": p_temps,
            "experiment_mean_values": [p_values[t] for t in p_temps],
            "experiment_replicates": [p_reps[t] for t in p_temps],
            "benchmark_paper": paper_doi.get(key[1]),
        }
        audit_series_sizes[f"experiment_primary_{len(p_temps)}_temps"] += 1

        if n_pairs_electable:
            w = round(1.0 / n_pairs_electable, 6)
            for i, a in enumerate(p_temps):
                for b in p_temps[i + 1:]:
                    if p_values[a] == p_values[b]:
                        continue
                    hi, lo = (a, b) if p_values[a] > p_values[b] else (b, a)
                    comparisons.append({
                        "experiment_id": exp, "experiment_hash": h,
                        "temperature_1": hi, "temperature_2": lo, "preferred": 1,
                        "comparison_weight": w, "provenance": provenance,
                    })
        if len(p_temps) >= 3:
            vmax = max(p_values.values())
            argmax = [t for t in p_temps if p_values[t] == vmax]
            if len(argmax) > 1:
                tied_maxima += 1
                continue
            t_star = argmax[0]
            runner = max((v for t, v in p_values.items() if t != t_star), default=None)
            near_tie = runner is not None and runner / vmax > 0.99
            optimum_type = ("boundary_low" if t_star == p_temps[0]
                            else "boundary_high" if t_star == p_temps[-1]
                            else "interior")
            optima.append({
                "experiment_id": exp, "experiment_hash": h,
                "best_temperature": t_star,
                "optimum_type": optimum_type, "near_tie": near_tie,
                "provenance": provenance,
            })

    used_dois = {r["provenance"]["doi_normalized"] for r in optima + comparisons}
    new_dois = sorted(d for d in used_dois if d not in paper_doi)
    new_paper = {d: f"paper_pazy_{i + 1:03d}" for i, d in enumerate(new_dois)}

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
                                           if not r["paper_id"].startswith("paper_pazy")}),
        "experiment_primary_temps_histogram": dict(audit_series_sizes),
        "dropped": dict(dropped),
    }
    return attach(optima), attach(comparisons), audit, new_paper


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--optimal", default=str(ROOT / "data/dataset/v1.0.1-prepazy/optimal_temperature.jsonl"))
    ap.add_argument("--pairs", default=str(ROOT / "data/dataset/v1.0.1-prepazy/temperature_pairs.jsonl"))
    ap.add_argument("--pazy", default=str(ROOT / "data/dataset/v1.0.1/pazy_assays.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "data/dataset/pazy_openplastic_candidate/pazy_series_labels_v2.json"))
    args = ap.parse_args()

    optima, comparisons, audit, new_paper = extract(
        load_lines(args.optimal), load_lines(args.pairs), load_lines(args.pazy))
    out = {
        "description": "PAZY series-derived labels, v2 condition-aware experiment-level "
                       "standard (scripts/extract_pazy_labels_v2.py); single assay "
                       "temperatures are never interpreted as optima; unrelated "
                       "experiments are never merged; one experiment yields one "
                       "optimum and one comparison set from its primary readout",
        "audit": audit,
        "new_paper_map": new_paper,
        "series_optima": optima, "series_comparisons": comparisons,
    }
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(audit, indent=1, default=str))
    n_new_o = sum(1 for r in optima if r["paper_id"].startswith("paper_pazy"))
    n_new_c = sum(1 for r in comparisons if r["paper_id"].startswith("paper_pazy"))
    print(f"\noptima {len(optima)} ({n_new_o} on new papers), "
          f"comparisons {len(comparisons)} ({n_new_c} on new papers)")
    print(f"benchmark papers touched: {audit['n_benchmark_papers_touched']}; "
          f"new papers: {audit['n_new_papers']}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
