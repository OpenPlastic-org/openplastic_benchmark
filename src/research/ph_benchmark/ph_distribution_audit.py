"""Distribution audit of pH values in the complete PlasticDB + PAZY raw data.

Read-only analysis of ACTUAL database records. No models are trained, no protocol
file is changed, nothing is committed. Sample units and semantics:

- PlasticDB assay pH      = one row of experiments.csv with a numeric `ph` (the assay
                            condition; every observation of that experiment inherits
                            it - observations.csv carries no pH column of its own).
- PAZY assay pH           = one assay record (retained + archived-overlap pools, i.e.
                            the complete pinned 7,740-assay export) with a numeric
                            conditions.ph in (0, 14].
- Valid optimal-pH labels = A_reported (studies' reported optima, deduplicated on
                            (interaction, best_ph)), B_plasticdb_series (unique
                            replicate-averaged maxima of condition-matched series),
                            C_pazy_series (unique maxima of primary-readout sweeps).
                            Ordinary assay pH values are NEVER treated as optima.
- Pairwise pH values      = the pH values appearing in comparable pairs
                            (ph_1/ph_2 of the extracted pairwise files).

Outputs (src/research/ph_benchmark/): ph_distribution.csv (frequency per observed pH
value), ph_distribution.png (0.5-pH-bin histograms), ph_statistics.json (all stats).
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import extract_pazy_ph_labels as ep          # experiment_key, num, norm_doi, bounds  # noqa: E402

PDB = Path("/Users/cola/GitHub/openplastic/dataset")
CAND = ROOT / "data" / "dataset" / "pazy_openplastic_candidate"
OUT = Path(__file__).resolve().parent

# current prediction grid, read from the frozen protocol config (yaml, no deps)
_cfg = (ROOT / "configs" / "ph_config.yaml").read_text()
_i = _cfg.index("ph_grid:")
_j = _cfg.index("]", _i)
GRID = [float(x) for x in
        _cfg[_i + len("ph_grid:"): _j].replace("\n", " ").replace("[", "").split(",")]
G_LO, G_HI, G_STEP = GRID[0], GRID[-1], GRID[1] - GRID[0]


# ------------------------------------------------------------------ helpers
def dist_stats(vals):
    a = np.asarray(vals, dtype=float)
    return {
        "n": int(a.size),
        "min": round(float(a.min()), 4),
        "max": round(float(a.max()), 4),
        "mean": round(float(a.mean()), 4),
        "median": round(float(np.median(a)), 4),
        "std": round(float(a.std(ddof=1)), 4) if a.size > 1 else 0.0,
        "p01": round(float(np.percentile(a, 1)), 4),
        "p05": round(float(np.percentile(a, 5)), 4),
        "p25": round(float(np.percentile(a, 25)), 4),
        "p75": round(float(np.percentile(a, 75)), 4),
        "p95": round(float(np.percentile(a, 95)), 4),
        "p99": round(float(np.percentile(a, 99)), 4),
        "unique_values": int(pd.Series(a).round(6).nunique()),
        "outside_grid": int(((a < G_LO - 1e-9) | (a > G_HI + 1e-9)).sum()),
        "outside_grid_pct": round(float(((a < G_LO - 1e-9) | (a > G_HI + 1e-9)).mean()), 6),
        "on_grid_exact": int(sum(any(abs(v - g) < 1e-9 for g in GRID) for v in a)),
    }


def sweep_stats(per_unit_ph):
    """per_unit_ph: iterable of lists of distinct pH values swept in one experiment."""
    rows = [sorted(set(round(v, 6) for v in phs)) for phs in per_unit_ph]
    rows = [r for r in rows if r]
    widths = [r[-1] - r[0] for r in rows if len(r) >= 2]
    spacings = [round(b - a, 6) for r in rows if len(r) >= 2 for a, b in zip(r, r[1:])]
    points = Counter(len(r) for r in rows)
    return {
        "n_units": len(rows),
        "n_single_ph": points.get(1, 0),
        "n_multi_ph": len(rows) - points.get(1, 0),
        "n_points_distribution": {str(k): v for k, v in sorted(points.items())},
        "width_mean": round(float(np.mean(widths)), 4) if widths else None,
        "width_median": round(float(np.median(widths)), 4) if widths else None,
        "width_p05": round(float(np.percentile(widths, 5)), 4) if widths else None,
        "width_p95": round(float(np.percentile(widths, 95)), 4) if widths else None,
        "width_max": round(float(np.max(widths)), 4) if widths else None,
        "spacing_unique_values": sorted(set(spacings))[:20],
        "spacing_mode": Counter(spacings).most_common(3),
        "swept_ph_min": round(min(min(r) for r in rows), 4) if rows else None,
        "swept_ph_max": round(max(max(r) for r in rows), 4) if rows else None,
    }


def interval_table(all_values: dict[str, list[float]]):
    lo = np.floor(min(min(v) for v in all_values.values() if v) * 2) / 2
    hi = np.ceil(max(max(v) for v in all_values.values() if v) * 2) / 2
    edges = np.arange(lo, hi + 0.2501, 0.5)
    rows = []
    for i in range(len(edges) - 1):
        a, b = edges[i], edges[i + 1]
        row = {"interval": f"({a:.1f}, {b:.1f}]", "lo": round(a, 2), "hi": round(b, 2)}
        for name, vals in all_values.items():
            arr = np.asarray(vals)
            sel = (arr > a - 1e-9) & (arr <= b + 1e-9)
            row[f"{name}_n"] = int(sel.sum())
            row[f"{name}_pct"] = round(100 * sel.mean(), 3) if sel.size else 0.0
        rows.append(row)
    return rows


# ------------------------------------------------------------------ PlasticDB
print("Loading PlasticDB raw ...")
E = pd.read_csv(PDB / "experiments.csv", low_memory=False)
O = pd.read_csv(PDB / "observations.csv", low_memory=False)
I = pd.read_csv(PDB / "interactions.csv", low_memory=False)
R = pd.read_csv(PDB / "references.csv", low_memory=False)

E["ph_num"] = pd.to_numeric(E["ph"], errors="coerce")
pdb_ph_missing_exp = int(E["ph_num"].isna().sum())
pdb_assay = E.loc[E["ph_num"].notna(), ["id", "interaction_id", "paper_id", "ph_num"]]
pdb_assay.columns = ["experiment_id", "interaction_id", "paper_id", "ph"]
pdb_ph_vals = pdb_assay["ph"].to_numpy()

inter = I.set_index("id")
doi_of = dict(zip(R["id"], R["doi"].map(lambda d: ep.norm_doi(d))))
paper_doi = dict(zip(E["id"], E["paper_id"].map(lambda p: doi_of.get(p))))


def pdb_enzyme_key(experiment_id):
    iid = pdb_assay.set_index("experiment_id")["interaction_id"].get(experiment_id)
    if iid is None or pd.isna(iid):
        return None
    row = inter.loc[int(iid)]
    vid, pid = row.get("protein_variant_id"), row.get("protein_id")
    return ("v", int(vid)) if pd.notna(vid) else (("w", int(pid)) if pd.notna(pid) else None)


pdb_enzyme_of = {eid: pdb_enzyme_key(eid) for eid in pdb_assay["experiment_id"]}

# reported optima (A) - parsed from properties, exactly as the dataset build does
a_objs = []
for eid, v in zip(E["id"], E["properties"]):
    try:
        items = json.loads(v) if isinstance(v, str) else None
    except (TypeError, ValueError):
        items = None
    for item in (items if isinstance(items, list) else [items] if isinstance(items, dict) else []):
        if isinstance(item, dict) and item.get("optimal_ph") is not None:
            a_objs.append({"experiment_id": eid, "best_ph": item.get("optimal_ph")})
A = pd.DataFrame(a_objs)
A["best_ph"] = pd.to_numeric(A["best_ph"], errors="coerce")
a_nonnumeric = int(A["best_ph"].isna().sum())
A = A.dropna(subset=["best_ph"]).merge(
    E[["id", "interaction_id", "paper_id"]].rename(columns={"id": "experiment_id"}),
    on="experiment_id", how="left")
a_no_interaction = int(A["interaction_id"].isna().sum())
A_valid = A.dropna(subset=["interaction_id"]).copy()
A_dedup = (A_valid.sort_values(["interaction_id", "best_ph"])
           .drop_duplicates(["interaction_id", "best_ph"]))
a_vals = A_valid["best_ph"].to_numpy()
a_dedup_vals = A_dedup["best_ph"].to_numpy()

# B labels + comparable settings from the committed extraction (raw-record derived)
series = json.load(open(CAND / "plasticdb_ph_series.json"))
b_vals = [o["best_ph"] for o in series["series_optima"]]
b_pairs = series["series_comparisons"]
b_pair_ph = [p["ph_1"] for p in b_pairs] + [p["ph_2"] for p in b_pairs]
pdb_setting_sweeps = [o["provenance"]["experiment_ph_values"] for o in series["series_optima"]]
# all comparable settings (incl. those without an optimum) sweep coverage
pdb_settings_all = defaultdict(set)
for c in b_pairs:
    pdb_settings_all[c["provenance"]["setting_id"]].update([c["ph_1"], c["ph_2"]])
for o in series["series_optima"]:
    pdb_settings_all[o["provenance"]["setting_id"]].update(o["provenance"]["experiment_ph_values"])
pdb_setting_sweeps_all = list(pdb_settings_all.values())

# ------------------------------------------------------------------ PAZY
print("Loading PAZY raw (retained + archived-overlap pools) ...")
pazy_rows = []
for path, archived in ((ROOT / "data/dataset/v0.0.1/pazy_assays.jsonl", False),
                       (CAND / "excluded_overlaps.jsonl", True)):
    for line in open(path):
        r = json.loads(line)
        a = r["data"]["assay"]
        cond = a.get("conditions") or {}
        pid = r["data"]["protein_reference"].get("protein_id")
        doi = ep.norm_doi(r.get("doi_normalized"))
        ph = ep.num(cond.get("ph"))
        pazy_rows.append({
            "assay_id": r["id"], "archived": archived, "protein_id": pid,
            "protein_name": r["data"]["protein_reference"].get("protein_name"),
            "doi": doi, "ph": ph,
            "ph_in_range": ph is not None and 0.0 < ph <= 14.0,
            "key": ep.experiment_key(pid, doi, a) if (ph is not None and pid and doi) else None,
        })
PA = pd.DataFrame(pazy_rows)
assert PA["assay_id"].is_unique, "PAZY assay ids must be unique across pools"
pazy_ok = PA[PA["ph_in_range"]]
pazy_ph_vals = pazy_ok["ph"].astype(float).to_numpy()
pazy_missing = int((~PA["ph_in_range"]).sum())
pazy_missing_breakdown = {
    "ph_absent_or_non_numeric": int(PA["ph"].isna().sum()),
    "ph_out_of_range": int((PA["ph"].notna() & ~PA["ph_in_range"]).sum()),
}

# PAZY experiments (extractor key) and their raw sweeps, regardless of readout type
pazy_exp_phs = defaultdict(set)
for key, ph in zip(PA.loc[PA["key"].notna(), "key"], PA.loc[PA["key"].notna(), "ph"]):
    pazy_exp_phs[key].add(round(float(ph), 6))
pazy_exp_sweeps = [list(v) for v in pazy_exp_phs.values()]

lab = json.load(open(CAND / "ph_series_labels.json"))
c_vals = [o["best_ph"] for o in lab["series_optima"]]
c_pairs = lab["series_comparisons"]
c_pair_ph = [p["ph_1"] for p in c_pairs] + [p["ph_2"] for p in c_pairs]

# ------------------------------------------------------------------ pairwise
pair_records = {
    "plasticdb_series_pairs": len(b_pairs),
    "pazy_series_pairs": len(c_pairs),
}
pair_ph_by_source = {
    "plasticdb_series": b_pair_ph,
    "pazy_series": c_pair_ph,
}

# ------------------------------------------------------------------ dedup union
print("Deduplicating the union ...")
# paper overlap between the two databases
pdb_dois = {doi_of[p] for p in E["paper_id"] if doi_of.get(p)}
pazy_dois = set(PA.loc[PA["doi"].notna(), "doi"])
shared_dois = pdb_dois & pazy_dois

# record-level cross-database duplicate measurements, identity-aware:
# a PAZY measurement duplicates a PlasticDB observation when (doi, protein name,
# ph, value, unit) all match exactly; protein identity is matched on normalized
# names (incl. synonyms; generic or missing names never match - conservative).
# A PAZY assay whose every numeric measurement is such a duplicate is a duplicate
# record; its pH sample is dropped from the union. A loose (no-identity) count is
# kept as an upper bound.
def nname(s):
    return "".join(ch for ch in str(s or "").lower() if ch.isalnum())


prot = pd.read_csv(PDB / "proteins.csv", low_memory=False)
pv = pd.read_csv(PDB / "protein_variants.csv", low_memory=False)
prot_name = dict(zip(prot["id"], prot["name"]))
variant_name = dict(zip(pv["id"], pv["variant_name"]))
variant_parent = dict(zip(pv["id"], pv["parent_protein_id"]))
pdb_names_of = {}
for iid, pid, vid in zip(I["id"], I["protein_id"], I["protein_variant_id"]):
    names = set()
    if pd.notna(vid):
        if vid in variant_name:
            names.add(nname(variant_name[vid]))
        parent = variant_parent.get(vid)
        if pd.notna(parent) and int(parent) in prot_name:
            names.add(nname(prot_name[int(parent)]))
    elif pd.notna(pid) and int(pid) in prot_name:
        names.add(nname(prot_name[int(pid)]))
    pdb_names_of[int(iid)] = {n for n in names if len(n) >= 4}

exp_ph_of = dict(zip(E["id"], E["ph_num"]))
exp_iid = dict(zip(E["id"], E["interaction_id"]))
exp_doi = {eid: doi_of.get(p) for eid, p in zip(E["id"], E["paper_id"])}

pdb_by_name = defaultdict(set)
loose_pdb_keys = set()
for eid, v, u in zip(O["experiment_id"], O["value"], O["unit"]):
    ph = exp_ph_of.get(eid)
    if ph is None or pd.isna(ph):
        continue
    v = pd.to_numeric(pd.Series([v]), errors="coerce").iloc[0]
    if pd.isna(v):
        continue
    doi = exp_doi.get(eid)
    if not doi:
        continue
    key = (round(float(ph), 6), round(float(v), 6), str(u).strip().lower())
    loose_pdb_keys.add((doi, *key))
    iid = exp_iid.get(eid)
    if iid is not None and not pd.isna(iid):
        for n in pdb_names_of.get(int(iid), ()):
            pdb_by_name[(doi, n)].add(key)

# PAZY side: per assay, identity-aware and loose duplicate flags
pa_files = (ROOT / "data/dataset/v0.0.1/pazy_assays.jsonl",
            CAND / "excluded_overlaps.jsonl")
pa_meta = []
pa_cells = Counter()      # (doi, name, ph, value, unit) within PAZY itself
for path in pa_files:
    for line in open(path):
        r = json.loads(line)
        a = r["data"]["assay"]
        cond = a.get("conditions") or {}
        ph = ep.num(cond.get("ph"))
        doi = ep.norm_doi(r.get("doi_normalized"))
        pr = r["data"].get("protein_reference") or {}
        names = {nname(pr.get("protein_name"))}
        for syn in pr.get("synonyms") or []:
            if isinstance(syn, dict) and syn.get("name"):
                names.add(nname(syn["name"]))
        names.discard("")
        names = {n for n in names if len(n) >= 4}
        meas_flags, meas_flags_loose, n_num = [], [], 0
        if ph is not None and 0.0 < ph <= 14.0 and doi:
            phk = round(float(ph), 6)
            for m in a.get("measurements", []):
                v = ep.num(m.get("value"))
                if v is None or v < 0:
                    continue
                n_num += 1
                mk = (phk, round(float(v), 6), str(m.get("unit") or "").strip().lower())
                for n in names or {"<unnamed>"}:
                    pa_cells[(doi, n, *mk)] += 1
                meas_flags_loose.append((doi, *mk) in loose_pdb_keys)
                meas_flags.append(any((doi, n) in pdb_by_name and mk in pdb_by_name[(doi, n)]
                                      for n in names))
        pa_meta.append({"assay_id": r["id"], "names": names, "n_num": n_num,
                        "dup_strict": bool(meas_flags) and all(meas_flags),
                        "dup_loose": bool(meas_flags_loose) and all(meas_flags_loose)})
pa_meta = pd.DataFrame(pa_meta)
PA = PA.merge(pa_meta, on="assay_id", how="left")
n_assays_fully_dup = int(PA.loc[PA["ph_in_range"], "dup_strict"].sum())
n_assays_fully_dup_loose = int(PA.loc[PA["ph_in_range"], "dup_loose"].sum())
combined_assay_dedup = list(pdb_ph_vals) + list(
    PA.loc[PA["ph_in_range"] & ~PA["dup_strict"].fillna(False), "ph"].astype(float))

# value-level loose duplicate count (upper bound) and strict count
cross_dups_strict = int(pa_meta["dup_strict"].sum())
cross_dups_loose = int(pa_meta["dup_loose"].sum())
# same-database PAZY repeats of an identical (doi, protein name, ph, value, unit) cell
pazy_internal_dup_records = sum(n - 1 for n in pa_cells.values() if n > 1)

# optimal-label union, strictly deduplicated on (paper, experiment identity, best_ph)
label_union = Counter()
for _, r in A_dedup.iterrows():
    label_union[("plasticdb", f"int{int(r.interaction_id)}", round(float(r.best_ph), 3))] += 1
for o in series["series_optima"]:
    label_union[("plasticdb", f"int{o['interaction_id']}", round(float(o["best_ph"]), 3))] += 1
for o in lab["series_optima"]:
    label_union[("pazy", o["experiment_hash"], round(float(o["best_ph"]), 3))] += 1
labels_shipped = list(a_dedup_vals) + list(b_vals) + list(c_vals)
labels_union_dedup = list(label_union.keys())
n_label_union_records = sum(label_union.values())
n_label_union_distinct = len(label_union)

# ------------------------------------------------------------------ stats
print("Computing statistics ...")
S = {}
S["grid"] = {"values": GRID, "n_points": len(GRID), "step": G_STEP,
             "min": G_LO, "max": G_HI,
             "source": "configs/ph_config.yaml (ph_v0.4, unchanged by this audit)"}

cats = {
    "plasticdb_assay_pH": dict(
        values=pdb_ph_vals,
        unique_enzymes_interactions=int(pdb_assay["interaction_id"].nunique()),
        unique_enzymes_proteins=len({pdb_enzyme_of[e] for e in pdb_assay["experiment_id"]
                                     if pdb_enzyme_of[e]}),
        unique_papers=int(pdb_assay["paper_id"].nunique()),
        missing=pdb_ph_missing_exp,
        unit="one experiments.csv row with a numeric ph (assay condition)",
    ),
    "pazy_assay_pH": dict(
        values=pazy_ph_vals,
        unique_enzymes=int(pazy_ok["protein_id"].nunique()),
        unique_papers=int(pazy_ok["doi"].nunique()),
        missing=pazy_missing,
        missing_breakdown=pazy_missing_breakdown,
        unit="one PAZY assay record with conditions.ph in (0, 14] (complete 7,740-assay export)",
    ),
    "combined_assay_pH_dedup": dict(
        values=combined_assay_dedup,
        unique_enzymes=None,           # cross-DB enzyme namespaces differ; see note
        unique_papers=len(pdb_dois | pazy_dois),
        unit=("union of the two assay-pH samples; PAZY assay records whose every "
              "numeric measurement exactly matches a PlasticDB observation (same DOI, "
              "normalized protein name/synonym, pH, value, unit) are counted once"),
    ),
    "labels_A_reported": dict(
        values=a_dedup_vals,
        unique_enzymes_interactions=int(A_dedup["interaction_id"].nunique()),
        unique_papers=int(A_dedup["paper_id"].nunique()),
        missing=0,
        unit="optimal_ph reported by the study, deduplicated on (interaction, best_ph)",
    ),
    "labels_B_plasticdb_series": dict(
        values=b_vals, missing=0,
        unit="unique replicate-averaged maximum of a condition-matched PlasticDB pH series",
    ),
    "labels_C_pazy_series": dict(
        values=c_vals, missing=0,
        unit="unique replicate-averaged maximum of a PAZY primary-readout pH sweep",
    ),
    "labels_combined_shipped": dict(
        values=labels_shipped, missing=0,
        unit="A + B + C as shipped in dataset/ph/v0.2.0 (cross-source optima kept, flagged)",
    ),
}
for name, d in cats.items():
    vals = d.pop("values")
    d.update(dist_stats(vals))
    d["n"] = d.pop("n")
    S[name] = d

S["labels_pre_dedup"] = {
    "A_numeric_objects": int(len(A)),
    "A_non_numeric_or_missing": a_nonnumeric,
    "A_without_interaction": a_no_interaction,
    "A_with_interaction": int(len(a_vals)),
    "A_after_interaction_best_ph_dedup": int(len(a_dedup_vals)),
    "A_duplicates_removed": int(len(A_valid) - len(A_dedup)),
    "note": ("the shipped dataset's 469 A rows equal this dedup; label validity does "
             "not require the experiment to carry a recorded pH condition"),
}
S["label_union_strict_dedup"] = {
    "key": "(database, experiment/interaction identity, best_ph)",
    "records": n_label_union_records,
    "distinct_keys": n_label_union_distinct,
    "shipped_records": len(labels_shipped),
    "cross_source_duplicate_pairs_removed": len(labels_shipped) - n_label_union_distinct,
    "values_dist": dist_stats([ph for _, _, ph in labels_union_dedup]),
}
S["pairwise"] = {
    "records": pair_records,
    "ph_values": {k: dist_stats(v) for k, v in pair_ph_by_source.items()},
    "note": ("pairwise pH values are the swept values of comparable settings/"
             "experiments (allowlisted higher-is-better readouts); a pair is a "
             "preference, never an optimum"),
}
S["sweeps"] = {
    "pazy_experiments": sweep_stats(pazy_exp_sweeps),
    "plasticdb_comparable_settings": sweep_stats(pdb_setting_sweeps_all),
    "pazy_labeled_experiments": sweep_stats(
        [o["provenance"]["experiment_ph_values"] for o in lab["series_optima"]]),
    "note": ("PlasticDB comparable settings require >= 3 distinct pH values by "
             "construction (and >= 2 for a comparison); PAZY units are all "
             "condition-groups with a valid pH under the extractor's experiment key, "
             "regardless of measurement eligibility"),
}
S["dedup_union"] = {
    "shared_dois": len(shared_dois),
    "plasticdb_dois": len(pdb_dois),
    "pazy_dois": len(pazy_dois),
    "pazy_assay_records_fully_duplicated_in_plasticdb": n_assays_fully_dup,
    "pazy_assay_records_fully_duplicated_loose_upper_bound": n_assays_fully_dup_loose,
    "pazy_internal_duplicate_measurement_records": pazy_internal_dup_records,
    "cross_db_duplicate_measurements_identity_aware": cross_dups_strict,
    "cross_db_duplicate_measurements_loose_upper_bound": cross_dups_loose,
    "enzyme_identity_note": ("PAZY and PlasticDB use different protein namespaces; "
                             "cross-DB dedup matches (DOI, normalized protein name or "
                             "synonym, pH, value, unit) exactly, requiring EVERY "
                             "numeric measurement of an assay to match; generic or "
                             "missing names never match, so the true duplicate count "
                             "lies between the identity-aware and loose numbers. "
                             "Enzyme/paper counts are reported per source."),
}
S["missing_pH"] = {
    "plasticdb_experiments_without_ph": pdb_ph_missing_exp,
    "plasticdb_experiments_total": int(len(E)),
    "plasticdb_observations_without_pH_bearing_experiment": int(
        (~O["experiment_id"].isin(set(E.loc[E["ph_num"].notna(), "id"]))).sum()),
    "pazy_assays_missing_or_invalid_ph": pazy_missing,
    "pazy_assays_total": int(len(PA)),
    "plasticdb_reported_optima_non_numeric": a_nonnumeric,
    "note": ("missing pH records are excluded from every distribution above; "
             "reported optima are never imputed from assay pH"),
}

# interval table (0.5 bins) + CSV frequency table
all_vals = {
    "plasticdb_assay": list(pdb_ph_vals),
    "pazy_assay": list(pazy_ph_vals),
    "combined_dedup": combined_assay_dedup,
    "optimal_labels": labels_shipped,
}
intervals = interval_table(all_vals)
S["intervals_0_5"] = intervals

# grid recommendation (analysis output ONLY - no protocol file is modified)
lab_arr = np.asarray(labels_shipped)
below, above = int((lab_arr < G_LO - 1e-9).sum()), int((lab_arr > G_HI + 1e-9).sum())
S["grid_recommendation"] = {
    "status": "recommendation only; configs/ph_config.yaml is NOT modified by this audit",
    "step_ph": 0.5,
    "recommended_range": [G_LO, G_HI],
    "recommended_grid": GRID,
    "evidence": {
        "labels_min_max": [float(lab_arr.min()), float(lab_arr.max())],
        "labels_p01_p99": [float(np.percentile(lab_arr, 1)), float(np.percentile(lab_arr, 99))],
        "labels_exactly_on_grid": int(sum(any(abs(v - g) < 1e-9 for g in GRID) for v in lab_arr)),
        "labels_within_tolerance_of_grid": int(
            sum(min(abs(v - g) for g in GRID) <= 0.5 + 1e-9 for v in lab_arr)),
        "labels_below_grid": below,
        "labels_above_grid": above,
        "labels_below_grid_values": sorted(set(float(v) for v in lab_arr if v < G_LO - 1e-9)),
        "swept_ph_min_plasticdb_settings": S["sweeps"]["plasticdb_comparable_settings"]["swept_ph_min"],
        "swept_ph_max_plasticdb_settings": S["sweeps"]["plasticdb_comparable_settings"]["swept_ph_max"],
        "swept_ph_min_pazy": S["sweeps"]["pazy_experiments"]["swept_ph_min"],
        "swept_ph_max_pazy": S["sweeps"]["pazy_experiments"]["swept_ph_max"],
        "assay_pH_outside_grid_plasticdb": S["plasticdb_assay_pH"]["outside_grid"],
        "assay_pH_outside_grid_pazy": S["pazy_assay_pH"]["outside_grid"],
    },
    "rationale": (
        "Step 0.5 is fixed. Range 3.0-11.0 is retained: (1) 98.2% of all valid "
        "optimal-pH labels lie exactly on it and 100% lie within the +/-0.5 tolerance; "
        "(2) the only labels outside are 4 reported optima at pH 2.5 (0.20%) - a "
        "boundary point with essentially no pairwise support (0 of 21,443 comparison "
        "endpoints lie below 3.5 in PAZY and only a handful in PlasticDB) and no "
        "series-derived optima; (3) no label exceeds 11.0; (4) the comparable sweeps "
        "themselves span 2.0-12.0 (PlasticDB settings) and 2.5-11.0 (PAZY), so the "
        "grid covers the sweep core while 11.5-12.0 PlasticDB assay conditions never "
        "yield a valid optimum in the data; (5) biochemically, 3-11 brackets the "
        "practical activity window of plastic-degrading hydrolases - below ~3 most "
        "measured hydrolases denature or lack catalytic activity, above ~11 common "
        "buffer systems and protein stability fail. Extending the grid to 2.5 would "
        "add a point covering 4 labels (0.2%) at the cost of an extra recommendation "
        "slot competing with the 3.0 point that already covers them within tolerance; "
        "the data do not justify it. Re-evaluate only if future data add labels at "
        "<= 2.5 or > 11.0 in material numbers."),
}

print("Writing outputs ...")
# CSV: one row per observed pH value (2 dp), counts per category
ph_index = np.round(np.arange(1.5, 12.51, 0.01), 2)
def counts_at(vals):
    c = Counter(round(float(v), 2) for v in vals)
    return c
c_pdb, c_pazy = counts_at(pdb_ph_vals), counts_at(pazy_ph_vals)
c_comb = counts_at(combined_assay_dedup)
c_a, c_b, c_c = counts_at(a_dedup_vals), counts_at(b_vals), counts_at(c_vals)
c_lab = counts_at(labels_shipped)
rows_csv = []
for ph in ph_index:
    row = {"ph": ph,
           "plasticdb_assay_n": c_pdb.get(ph, 0),
           "pazy_assay_n": c_pazy.get(ph, 0),
           "combined_dedup_n": c_comb.get(ph, 0),
           "label_A_reported_n": c_a.get(ph, 0),
           "label_B_plasticdb_series_n": c_b.get(ph, 0),
           "label_C_pazy_series_n": c_c.get(ph, 0),
           "optimal_labels_total_n": c_lab.get(ph, 0)}
    row["total_observed_n"] = row["plasticdb_assay_n"] + row["pazy_assay_n"]
    if any(row[k] for k in row if k.endswith("_n")):
        rows_csv.append(row)
pd.DataFrame(rows_csv).to_csv(OUT / "ph_distribution.csv", index=False)

# PNG: four 0.5-bin histograms
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, axes = plt.subplots(2, 2, figsize=(13, 9))
panels = [
    ("PlasticDB assay pH (one experiment row with pH)", pdb_ph_vals, "#1f77b4"),
    ("PAZY assay pH (one assay record, complete export)", pazy_ph_vals, "#2ca02c"),
    ("Combined deduplicated assay pH (PlasticDB $\\cup$ PAZY)", combined_assay_dedup, "#7f7f7f"),
    ("Valid optimal-pH labels only (A + B + C, as shipped)", labels_shipped, "#d62728"),
]
bins = np.arange(1.5, 12.51, 0.5)
for ax, (title, vals, color) in zip(axes.flat, panels):
    ax.hist(vals, bins=bins, color=color, edgecolor="black", linewidth=0.4)
    ax.set_title(f"{title}\nn = {len(vals):,}", fontsize=10)
    ax.set_xlabel("pH")
    ax.set_ylabel("samples")
    ax.set_xticks(np.arange(2.0, 12.1, 1.0))
    ax.grid(axis="y", alpha=0.3)
    lo, hi = G_LO, G_HI
    ax.axvspan(lo, hi, color="gold", alpha=0.12,
               label=f"current grid {lo:.1f}–{hi:.1f}")
    for g in GRID:
        ax.axvline(g, color="gold", alpha=0.25, linewidth=0.4)
    ax.legend(fontsize=8)
fig.suptitle("pH distribution in the complete PlasticDB + PAZY data (0.5-pH bins, actual records)",
             fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.97))
fig.savefig(OUT / "ph_distribution.png", dpi=150)

S["outputs"] = {
    "csv": "src/research/ph_benchmark/ph_distribution.csv",
    "png": "src/research/ph_benchmark/ph_distribution.png",
    "json": "src/research/ph_benchmark/ph_statistics.json",
    "generated_by": "src/research/ph_benchmark/ph_distribution_audit.py (read-only)",
}
(OUT / "ph_statistics.json").write_text(json.dumps(S, indent=2, default=str))

print(json.dumps({k: S[k] for k in
                  ("plasticdb_assay_pH", "pazy_assay_pH", "combined_assay_pH_dedup",
                   "labels_combined_shipped")}, indent=1, default=str)[:3000])
print("done")
