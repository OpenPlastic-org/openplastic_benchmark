"""Build the pH benchmark dataset (task namespace dataset/ph/<version>).

Two label sources, mirroring the temperature benchmark's A/B/C structure:

  A_reported     PlasticDB 2026.48 `experiments.properties.optimal_ph` - explicit
                 reported optima. Features come from the SAME pipeline as the
                 temperature benchmark (openplastic/prediction/build_dataset.py), with
                 two documented deviations:
                 - Tm lgb-imputation is not re-run; tm_filled/tm_known are backfilled
                   from the temperature release by enzyme_id where the pH row has no
                   measured Tm (that imputer used sequences only, never labels).
                 - esm_pc/dpc components are joined from
                   features/enzyme_embeddings.parquet by enzyme_id (the same values the
                   temperature records carry).
                 The assay `ph` column is EXCLUDED from features (it is the predicted
                 variable - the dual of the temperature benchmark excluding assay
                 temperature); `assay_temperature_c` is included instead.

  C_pazy_series  PAZY activity-vs-pH sweeps validated by scripts/extract_pazy_ph_labels.py
                 (v2 condition-aware standard, pH swept / temperature fixed). Sequences
                 attach ONLY via exact normalized protein-name match within the same DOI
                 with a unique result; everything else stays null.

Outputs under dataset/ph/<version>/:
    optimal_ph.jsonl, ph_pairs.jsonl, ph_assays.jsonl, feature_schema.json,
    dataset_card.md, metadata.json

Nothing is invented: every record traces to a real published experiment; features the
source does not provide are null, never zero.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import types
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
SRC = (HERE / "../openplastic").resolve()
CAND = HERE / "data" / "dataset" / "pazy_openplastic_candidate"

sys.path.insert(0, str(HERE / "tools"))
sys.path.insert(0, str(SRC / "prediction"))
import export_dataset as exp          # jsonable, clean_seq, enzyme_index, ...  # noqa: E402

# stub lightgbm so build_dataset imports without the local DYLD workaround; the Tm
# imputer is replaced below and never constructs a model.
if "lightgbm" not in sys.modules:
    _lgb = types.ModuleType("lightgbm")
    _lgb.LGBMRegressor = object
    _lgb.LGBMClassifier = object
    sys.modules["lightgbm"] = _lgb
import build_dataset as bd            # noqa: E402


def _impute_tm_basic(df: pd.DataFrame, mode: str) -> pd.DataFrame:
    """Measured Tm only; no sequence-model imputation (pH rows backfill from release)."""
    df = df.copy()
    df["tm_filled"] = df["tm_self"].fillna(df["tm_parent"])
    df["tm_known"] = df["tm_filled"].notna().astype(float)
    return df


bd.impute_tm = _impute_tm_basic

TIME_TO_H = bd.TIME_TO_H
CAT_FEATURES = [
    "actor_type", "experimental_system", "enzyme_preparation", "family",
    "plastic", "substrate_form", "method_category", "measurement_type",
    "domain", "phylum", "genus", "buffer",
]
NUM_BASE = [
    "assay_temperature_c", "log_time_h", "crystallinity",
    "tm_self", "tm_parent", "tm_filled", "tm_known", "n_mutations", "seq_len",
    "thermo_lineage",
]
ESM_COLS = [f"esm_pc{i}" for i in range(16)] + \
           [f"esm_dpc{i}" for i in range(4)] + ["esm_delta_norm"]
NUM_FEATURES = NUM_BASE + ESM_COLS
FEATURES = CAT_FEATURES + NUM_FEATURES
PH_MIN, PH_MAX = 0.0, 14.0


def norm_doi(d):
    d = str(d or "").strip().lower()
    for pre in ("https://doi.org/", "http://dx.doi.org/", "https://dx.doi.org/",
                "dx.doi.org/", "doi.org/", "doi:"):
        if d.startswith(pre):
            d = d[len(pre):]
    return d


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with open(path, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, separators=(",", ":"), sort_keys=False) + "\n")


def year_for(paper_id: str | None, year_of: dict) -> float | None:
    """paper_year only exists for PlasticDB-numbered papers (paper_NNNN)."""
    if paper_id and re.fullmatch(r"paper_\d+", paper_id):
        return exp.jsonable(year_of.get(int(paper_id.split("_")[1])))
    return None


def duration_to_h(value, unit):
    v = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    f = TIME_TO_H.get(str(unit or "").strip().lower())
    return None if v is None or pd.isna(v) or f is None else float(v) * f


# --------------------------------------------------------------------------- sources
def load_plasticdb():
    E = pd.read_csv(SRC / "data/dataset/experiments.csv", low_memory=False)
    refs = pd.read_csv(SRC / "data/dataset/references.csv", low_memory=False)
    plastics = pd.read_csv(SRC / "data/dataset/plastics.csv")
    prot = pd.read_csv(SRC / "data/dataset/proteins.csv", low_memory=False)
    return E, refs, plastics, prot


def tm_from_release() -> dict[str, tuple[float, float]]:
    """enzyme_id -> (tm_filled, tm_known) from the temperature release (imputer output)."""
    vals: dict[str, tuple[float, float]] = {}
    for name in ("optimal_temperature.jsonl", "temperature_pairs.jsonl"):
        for line in open(HERE / "data" / "dataset" / "v1.0.1" / name):
            r = json.loads(line)
            f = (r.get("features") or {})
            eid = r.get("enzyme_id")
            if eid and f.get("tm_filled") is not None and eid not in vals:
                vals[eid] = (f["tm_filled"], float(f.get("tm_known") or 0.0))
    return vals


def esm_from_parquet() -> pd.DataFrame:
    return pd.read_parquet(HERE / "data" / "features" / "enzyme_embeddings.parquet")


def name_match_sequences(prot: pd.DataFrame):
    """DOI -> normalized name -> set(sequences); for exact-match-only PAZY attachment."""
    by_doi: dict[str, dict[str, set[str]]] = {}
    for r in prot.itertuples():
        if not isinstance(r.sequence, str):
            continue
        doi = norm_doi(r.paper_doi) if isinstance(r.paper_doi, str) else ""
        if not doi:
            continue
        for nm in (r.name, r.uniprot_protein_name):
            key = re.sub(r"[^a-z0-9]+", "", str(nm).lower()) if isinstance(nm, str) else ""
            if key:
                by_doi.setdefault(doi, {}).setdefault(key, set()).add(exp.clean_seq(r.sequence))
    return by_doi


# --------------------------------------------------------------------------- features
def features_from_efrow(r, measurement_type, buffer_of, tm_rel, esm_by_enz,
                        enzyme_id) -> dict:
    """The 42 feature columns for a PlasticDB experiment-feature row (A and B rows)."""
    feats = {}
    for c in ("actor_type", "experimental_system", "enzyme_preparation", "family",
              "plastic", "substrate_form", "method_category", "domain", "phylum",
              "genus", "thermo_lineage", "tm_self", "tm_parent", "n_mutations",
              "seq_len"):
        feats[c] = exp.jsonable(getattr(r, c, None))
    feats["measurement_type"] = measurement_type
    feats["buffer"] = exp.jsonable(buffer_of.get(int(r.experiment_id)))
    feats["assay_temperature_c"] = exp.jsonable(r.T)
    feats["log_time_h"] = (None if pd.isna(r.duration_h)
                           else round(float(np.log1p(r.duration_h)), 6))
    feats["crystallinity"] = exp.jsonable(r.crystallinity)
    tf, tk = (exp.jsonable(r.tm_filled), exp.jsonable(r.tm_known))
    if tf is None and enzyme_id in tm_rel:                   # backfill from release
        tf, tk = tm_rel[enzyme_id]
        tf, tk = exp.jsonable(tf), exp.jsonable(tk)
    feats["tm_filled"], feats["tm_known"] = tf, tk
    for c in ESM_COLS:
        feats[c] = None
    if enzyme_id and esm_by_enz is not None and enzyme_id in esm_by_enz.index:
        row = esm_by_enz.loc[enzyme_id]
        for c in ESM_COLS:
            feats[c] = exp.jsonable(row.get(c))
    return feats


# --------------------------------------------------------------------------- A labels
def pdb_context(E, refs, plastics, ident, enz, esm) -> dict:
    """Shared lookup tables for PlasticDB-derived rows (A_reported, B_plasticdb_series)."""
    key_w = dict(zip(enz[enz["kind"] == "wild_type"]["key"].map(lambda k: k[1]),
                     enz[enz["kind"] == "wild_type"]["enzyme_id"]))
    key_v = dict(zip(enz[enz["kind"] == "variant"]["key"].map(lambda k: k[1]),
                     enz[enz["kind"] == "variant"]["enzyme_id"]))
    seq_of = dict(zip(enz["enzyme_id"], enz["sequence"]))
    doi_raw = dict(zip(refs["id"], refs["doi"]))
    year_of = dict(zip(refs["id"], refs["year"]))
    plastic_full = {}
    for pr_ in plastics.itertuples():
        if isinstance(pr_.abbreviation, str) and isinstance(pr_.full_name, str):
            plastic_full.setdefault(pr_.abbreviation, pr_.full_name)
    return {
        "key_w": key_w, "key_v": key_v, "seq_of": seq_of,
        "ident": ident.set_index("interaction_id"),
        "doi_raw": doi_raw, "year_of": year_of,
        "plastic_full": plastic_full,
        "esm_by_enz": esm.set_index("enzyme_id") if len(esm) else None,
        "buffer_of": dict(zip(E["id"], E["buffer"])),
    }


def enzyme_identity(iid, ctx) -> tuple[str | None, str | None, str | None]:
    """(enzyme_id, sequence, organism) for a PlasticDB interaction id."""
    ident = ctx["ident"]
    info = ident.loc[iid] if iid in ident.index else None
    if info is None:
        return None, None, None
    vid, pid = info["protein_variant_id"], info["protein_id"]
    enzyme_id = (ctx["key_v"].get(int(vid)) if pd.notna(vid)
                 else ctx["key_w"].get(int(pid)) if pd.notna(pid) else None)
    organism = (info["organism_name"] if isinstance(info["organism_name"], str) else None)
    return enzyme_id, ctx["seq_of"].get(enzyme_id), organism


def build_a_rows(E, refs, plastics, ident, enz, tm_rel, esm) -> tuple[list[dict], dict]:
    IF = bd.build_interaction_features(E, "aac")
    EF = bd.build_experiment_features(E, IF)

    objs = []
    for v in E["properties"]:
        try:
            items = json.loads(v) if isinstance(v, str) else None
        except (TypeError, ValueError):
            items = None
        for item in (items if isinstance(items, list) else [items] if isinstance(items, dict) else []):
            if isinstance(item, dict) and item.get("optimal_ph") is not None:
                objs.append(item)
    a = pd.DataFrame([{
        "experiment_id": o.get("experiment_id"),
        "best_ph": o.get("optimal_ph"),
        "reported_substrate": o.get("substrate"),
        "assay_notes": o.get("assay_notes"),
    } for o in objs])
    a["best_ph"] = pd.to_numeric(a["best_ph"], errors="coerce")
    a = a.dropna(subset=["experiment_id", "best_ph"])
    a = a[(a["best_ph"] > PH_MIN) & (a["best_ph"] <= PH_MAX)]
    n_obj = len(a)
    a = a.merge(EF.drop(columns=["properties"]), on="experiment_id", how="inner")
    a = a.drop_duplicates(["interaction_id", "best_ph"])
    a = a.sort_values(["paper_id", "interaction_id", "best_ph"]).reset_index(drop=True)
    print(f"A: {n_obj} numeric optimal_ph objects -> {len(a)} rows after merges/dedup")

    ctx = pdb_context(E, refs, plastics, ident, enz, esm)
    doi_raw, year_of = ctx["doi_raw"], ctx["year_of"]

    rows = []
    for i, r in enumerate(a.itertuples(index=False), start=1):
        iid = r.interaction_id
        enzyme_id, sequence, organism = enzyme_identity(iid, ctx)
        feats = features_from_efrow(r, "activity_detected", ctx["buffer_of"], tm_rel,
                                    ctx["esm_by_enz"], enzyme_id)

        pid_num = int(r.paper_id)
        rows.append({
            "id": f"ph_optimal_{i:06d}",
            "paper_id": f"paper_{pid_num:04d}",
            "doi": doi_raw.get(pid_num) if isinstance(doi_raw.get(pid_num), str) else None,
            "paper_year": exp.jsonable(year_of.get(pid_num)),
            "experiment_id": f"interaction_{int(iid):06d}",
            "enzyme_id": enzyme_id,
            "enzyme_sequence": sequence,
            "organism": organism,
            "polymer": r.plastic if isinstance(r.plastic, str) else None,
            "polymer_full_name": (ctx["plastic_full"].get(r.plastic)
                                  if isinstance(r.plastic, str) else None),
            "label_source": "A_reported",
            "best_ph": exp.jsonable(r.best_ph),
            "tested_ph_values": None,        # deliberately null: tested pH bracket the answer
            "features": feats,
            "provenance": {
                "source": "PlasticDB 2026.48 experiments.properties.optimal_ph",
                "reported_substrate": exp.jsonable(r.reported_substrate),
            },
        })
    return rows, EF


# --------------------------------------------------------------------------- C / B rows
def pazy_features(prov: dict, seq: str | None) -> dict:
    cond = prov.get("conditions") or {}
    mat = prov.get("material") or {}
    dur_h = duration_to_h(cond.get("duration_value"), cond.get("duration_unit"))
    f = {c: None for c in FEATURES}
    f["enzyme_preparation"] = exp.jsonable(cond.get("enzyme_preparation"))
    f["plastic"] = exp.jsonable(prov.get("polymer_family_for_review"))
    f["substrate_form"] = exp.jsonable(mat.get("form"))
    f["buffer"] = exp.jsonable(prov.get("buffer"))
    f["assay_temperature_c"] = exp.jsonable(cond.get("temperature_c"))
    f["log_time_h"] = None if dur_h is None else round(float(np.log1p(dur_h)), 6)
    f["crystallinity"] = exp.jsonable(mat.get("crystallinity_percent"))
    f["seq_len"] = len(seq) if seq else None
    return f


def build_c_and_b_rows(labels_json: dict, refs, plastics, prot,
                       a_rows: list[dict] | None = None) -> tuple[list[dict], list[dict], dict]:
    doi2refsid = {}
    for r in refs.itertuples():
        d = norm_doi(r.doi) if isinstance(r.doi, str) else ""
        if d and d not in doi2refsid:
            doi2refsid[d] = int(r.id)
    year_of = dict(zip(refs["id"], refs["year"]))
    doi_raw = dict(zip(refs["id"], refs["doi"]))
    plastic_full = {}
    for pr_ in plastics.itertuples():
        if isinstance(pr_.abbreviation, str) and isinstance(pr_.full_name, str):
            plastic_full.setdefault(pr_.abbreviation, pr_.full_name)
    by_doi_names = name_match_sequences(prot)
    # same-enzyme cross-source review set: A-row sequences by DOI (the two sources may
    # describe the same enzyme; PlasticDB has no protein-id mapping to PAZY)
    a_seq_by_doi: dict[str, set[str]] = {}
    for r in a_rows or []:
        if r.get("doi") and r.get("enzyme_sequence"):
            a_seq_by_doi.setdefault(r["doi"].strip().lower(), set()).add(r["enzyme_sequence"])

    # remap extractor-minted papers against the PlasticDB DOI universe
    paper_remap = {}
    for doi, pid in labels_json["new_paper_map"].items():
        paper_remap[pid] = (f"paper_{doi2refsid[doi]:04d}" if doi in doi2refsid else pid)

    def paper_of(prov):
        doi = norm_doi(prov["doi_normalized"])
        if prov.get("benchmark_paper"):
            return prov["benchmark_paper"], doi, doi
        rid = doi2refsid.get(doi)
        if rid is not None:
            return f"paper_{rid:04d}", doi_raw.get(rid), doi
        return paper_remap.get(
            next((p for d, p in labels_json["new_paper_map"].items() if d == doi), None), None), doi, doi

    def sequence_for(prov):
        doi = norm_doi(prov["doi_normalized"])
        key = re.sub(r"[^a-z0-9]+", "", str(prov.get("protein_name") or "").lower())
        cands = by_doi_names.get(doi, {}).get(key, set())
        return next(iter(cands)) if len(cands) == 1 else None

    def provenance_block(prov: dict, seq: str | None) -> dict:
        block = {
            "extraction": prov["extraction"],
            "experiment_hash": prov["experiment_hash"],
            "primary_readout": prov["primary_readout"],
            "in_temperature_overlap": bool(prov.get("in_temperature_overlap")),
            "sequence_source": ("plasticdb_exact_name_doi_match" if seq else None),
        }
        if seq:
            same = a_seq_by_doi.get(norm_doi(prov["doi_normalized"]), set())
            if seq in same:
                block["cross_source_optimum"] = (
                    "same enzyme also carries a PlasticDB reported optimum in this release")
        return block

    opt_rows, pair_rows = [], []
    for i, o in enumerate(sorted(labels_json["series_optima"],
                                 key=lambda r: (r["paper_id"], r["experiment_id"], r["best_ph"])), 1):
        prov = o["provenance"]
        paper_id, doi, _ = paper_of(prov)
        seq = sequence_for(prov)
        opt_rows.append({
            "id": f"ph_pazy_optimal_{i:03d}",
            "paper_id": paper_id,
            "doi": doi,
            "paper_year": year_for(paper_id, year_of),
            "experiment_id": o["experiment_id"],
            "enzyme_id": None,
            "enzyme_sequence": seq,
            "organism": None,
            "polymer": o.get("polymer_family"),
            "polymer_full_name": plastic_full.get(o.get("polymer_family")),
            "label_source": "C_pazy_series",
            "best_ph": exp.jsonable(o["best_ph"]),
            "optimum_type": o["optimum_type"],
            "near_tie": bool(o["near_tie"]),
            "tested_ph_values": prov.get("experiment_ph_values"),
            "features": pazy_features(prov, seq),
            "provenance": {
                **provenance_block(prov, seq),
                "n_digitized_measurements": prov.get("n_digitized"),
                "n_approximate_values": prov.get("n_approximate"),
                "readouts_agree_on_peak": prov.get("readouts_agree_on_peak"),
            },
        })
    for i, c in enumerate(sorted(labels_json["series_comparisons"],
                                 key=lambda r: (r["paper_id"], r["experiment_id"],
                                                r["ph_1"], r["ph_2"])), 1):
        prov = c["provenance"]
        paper_id, doi, _ = paper_of(prov)
        seq = sequence_for(prov)
        ph1, ph2 = exp.jsonable(c["ph_1"]), exp.jsonable(c["ph_2"])
        row = {
            "id": f"ph_pair_{i:06d}",
            "paper_id": paper_id,
            "doi": doi,
            "paper_year": year_for(paper_id, year_of),
            "experiment_id": c["experiment_id"],
            "enzyme_id": None,
            "enzyme_sequence": seq,
            "organism": None,
            "polymer": c.get("polymer_family"),
            "polymer_full_name": plastic_full.get(c.get("polymer_family")),
            "label_source": "C_pazy_series",
            "features": pazy_features(prov, seq),
            "provenance": provenance_block(prov, seq),
        }
        # alternate the stored order so `preferred` is not always 1 (temperature export rule)
        if i % 2 == 0:
            row.update(ph_1=ph2, ph_2=ph1, preferred=2)
        else:
            row.update(ph_1=ph1, ph_2=ph2, preferred=1)
        row["comparison_weight"] = exp.jsonable(c["comparison_weight"])
        if c.get("readout_rank") is not None:      # v0.2.0: all-readouts comparisons
            row["provenance"]["readout_rank"] = c["readout_rank"]
            row["provenance"]["readout"] = c.get("readout")
        pair_rows.append(row)
    return opt_rows, pair_rows, paper_remap


# --------------------------------------------------------------------------- B rows
def build_b_rows(series_json: dict, EF: pd.DataFrame, E, refs, plastics, ident, enz,
                 tm_rel, esm, a_rows: list[dict],
                 pair_id_start: int) -> tuple[list[dict], list[dict], int]:
    """PlasticDB condition-matched pH series (scripts/extract_plasticdb_ph_series.py).

    Full PlasticDB identity (enzyme_id, sequence, organism, ESM features) via the same
    path as A_reported rows; features come from the setting's representative experiment
    row (conditions are constant within a setting by construction; pH is excluded from
    features). Pairs continue the ph_pair_* id sequence and the preferred-order
    alternation after the C_pazy_series pairs.
    """
    ctx = pdb_context(E, refs, plastics, ident, enz, esm)
    doi_raw, year_of = ctx["doi_raw"], ctx["year_of"]
    ef_by_id = {int(t.experiment_id): t
                for t in EF.drop(columns=["properties"]).itertuples(index=False)}
    a_keys = {(r["experiment_id"], float(r["best_ph"])) for r in a_rows
              if r["label_source"] == "A_reported"}

    def base_row(meta: dict, r) -> dict:
        iid = meta["interaction_id"]
        enzyme_id, sequence, organism = enzyme_identity(iid, ctx)
        feats = features_from_efrow(r, meta["measurement_type"], ctx["buffer_of"],
                                    tm_rel, ctx["esm_by_enz"], enzyme_id)
        pid_num = meta["paper_id"]
        polymer = meta.get("polymer")
        return {
            "paper_id": f"paper_{pid_num:04d}",
            "doi": doi_raw.get(pid_num) if isinstance(doi_raw.get(pid_num), str) else None,
            "paper_year": exp.jsonable(year_of.get(pid_num)),
            "experiment_id": f"interaction_{int(iid):06d}",
            "enzyme_id": enzyme_id,
            "enzyme_sequence": sequence,
            "organism": organism,
            "polymer": polymer,
            "polymer_full_name": ctx["plastic_full"].get(polymer)
            if isinstance(polymer, str) else None,
            "features": feats,
        }

    def provenance(prov: dict, cross: bool) -> dict:
        block = {
            "source": ("PlasticDB 2026.48 observations.csv condition-matched pH series "
                       "(temperature-pipeline setting rules, pH swept)"),
            "setting_id": prov["setting_id"],
            "measurement_type": prov["measurement_type"],
            "unit": prov["unit"],
            "time_h": prov["time_h"],
            "assay_temperature_c": prov["assay_temperature_c"],
            "n_observations": prov["n_observations"],
            "experiment_ph_values": prov["experiment_ph_values"],
            "experiment_mean_values": prov["experiment_mean_values"],
            "experiment_replicates": prov["experiment_replicates"],
        }
        if cross:
            block["cross_source_optimum"] = (
                "same interaction also carries a PlasticDB reported optimum at this pH")
        return block

    opt_rows = []
    for i, o in enumerate(sorted(series_json["series_optima"],
                                 key=lambda r: (r["paper_id"], r["interaction_id"],
                                                r["best_ph"], r["setting_id"])), 1):
        prov = o["provenance"]
        r = ef_by_id[int(prov["representative_experiment_id"])]
        row = {"id": f"ph_pdb_optimal_{i:03d}", **base_row(prov, r),
               "label_source": "B_plasticdb_series",
               "best_ph": exp.jsonable(o["best_ph"]),
               "optimum_type": o["optimum_type"],
               "near_tie": bool(o["near_tie"]),
               "tested_ph_values": prov["experiment_ph_values"],
               "provenance": provenance(
                   prov, (o["interaction_id"], float(o["best_ph"])) in a_keys)}
        opt_rows.append(row)

    pair_rows = []
    for j, c in enumerate(sorted(series_json["series_comparisons"],
                                 key=lambda r: (r["paper_id"], r["interaction_id"],
                                                r["ph_1"], r["ph_2"], r["setting_id"]))):
        prov = c["provenance"]
        r = ef_by_id[int(prov["representative_experiment_id"])]
        i = pair_id_start + j
        row = {"id": f"ph_pair_{i:06d}", **base_row(prov, r),
               "label_source": "B_plasticdb_series",
               "provenance": provenance(prov, cross=False)}
        ph1, ph2 = exp.jsonable(c["ph_1"]), exp.jsonable(c["ph_2"])
        if i % 2 == 0:
            row.update(ph_1=ph2, ph_2=ph1, preferred=2)
        else:
            row.update(ph_1=ph1, ph_2=ph2, preferred=1)
        row["comparison_weight"] = exp.jsonable(c["comparison_weight"])
        pair_rows.append(row)
    return opt_rows, pair_rows, pair_id_start + len(pair_rows)


# --------------------------------------------------------------------------- assays file
def build_assay_rows() -> list[dict]:
    rows = []
    for path, archived in ((HERE / "data/dataset/v0.0.1/pazy_assays.jsonl", False),
                           (CAND / "excluded_overlaps.jsonl", True)):
        for line in open(path):
            r = json.loads(line)
            r["record_type"] = "pazy_ph_assay"
            r["in_temperature_overlap"] = archived
            rows.append(r)
    rows.sort(key=lambda r: r["id"])
    return rows


# ------------------------------------------------------------------- activity file
def build_activity_rows() -> list[dict]:
    """Auxiliary activity-at-pH records from both databases (never labels, never scored).

    PAZY rows come from scripts/extract_pazy_ph_labels.py --activity-out; PlasticDB rows
    from scripts/extract_plasticdb_ph_series.py --activity-out (default paths). Direction
    classes are already set by the extractors; this only tags the source and orders.
    """
    rows = []
    for path, source in ((CAND / "pazy_ph_activity.jsonl", "pazy"),
                         (CAND / "plasticdb_ph_activity.jsonl", "plasticdb")):
        for line in open(path):
            r = json.loads(line)
            r["source"] = source
            rows.append(r)
    rows.sort(key=lambda r: (r["source"], str(r.get("paper_id")), r.get("experiment_id"),
                             r.get("ph")))
    return rows


# --------------------------------------------------------------------------- schema/docs
def feature_schema(opt: list[dict], pairs: list[dict]) -> dict:
    docs_cat = {
        "actor_type": "Whether the tested agent is a wild-type enzyme, an engineered variant, or a whole organism.",
        "experimental_system": "Cell-free purified enzyme versus a whole living organism.",
        "enzyme_preparation": "How the enzyme was prepared (purified, crude extract, immobilised, ...).",
        "family": "Parent protein group; rare groups are collapsed into 'other'.",
        "plastic": "Polymer abbreviation; rare polymers are collapsed into 'other'.",
        "substrate_form": "Physical form of the polymer substrate (film, powder, emulsion, ...).",
        "method_category": "Assay family used to measure degradation.",
        "measurement_type": "The specific readout recorded.",
        "domain": "Taxonomic domain of the source organism.",
        "phylum": "Taxonomic phylum of the source organism.",
        "genus": "Taxonomic genus of the source organism; rare genera collapsed into 'other'.",
        "buffer": "Reaction buffer, as reported (free text; sparse and heterogeneous).",
    }
    docs_num = {
        "assay_temperature_c": ("Assay temperature in degrees Celsius. Known before the "
                                "experiment runs; the dual of the temperature benchmark's "
                                "`ph` field."),
        "log_time_h": "Natural log of assay duration in hours.",
        "crystallinity": "Crystallinity of the polymer substrate (percent).",
        "tm_self": "Measured melting temperature of this protein.",
        "tm_parent": "Measured melting temperature of the parent wild type.",
        "tm_filled": "tm_self, else tm_parent, else the temperature release's sequence-based estimate.",
        "tm_known": "1 when tm_filled is a measured value, 0 when estimated.",
        "n_mutations": "Number of point mutations relative to the parent.",
        "seq_len": "Protein sequence length in residues.",
        "thermo_lineage": "1 when the source organism's lineage contains 'therm'.",
    }
    fields = {}
    for c in CAT_FEATURES:
        vals = sorted({r["features"].get(c) for r in opt + pairs} | set(), key=str)
        fields[c] = {
            "type": "categorical", "unit": None, "description": docs_cat[c],
            "missing_value": None,
            "available_before_experiment": c not in ("method_category", "measurement_type"),
            "allowed_values": [v for v in vals if v is not None],
            "completeness_optimal": round(float(np.mean([r["features"].get(c) is not None for r in opt])), 4),
            "completeness_pairs": round(float(np.mean([r["features"].get(c) is not None for r in pairs])), 4),
        }
    for c in NUM_FEATURES:
        if c.startswith("esm_pc"):
            desc = "Principal component of the mean-pooled ESM-2 (35M) sequence embedding."
        elif c.startswith("esm_dpc"):
            desc = ("Principal component of the variant-minus-parent ESM-2 embedding shift; "
                    "0 for wild types.")
        elif c == "esm_delta_norm":
            desc = "Magnitude of the variant-minus-parent ESM-2 embedding shift."
        else:
            desc = docs_num[c]
        pre_exp = c not in ("method_category", "measurement_type", "log_time_h")
        fields[c] = {
            "type": "number",
            "unit": "degrees Celsius" if c in ("tm_self", "tm_parent", "tm_filled",
                                               "assay_temperature_c") else
                   "residues" if c == "seq_len" else
                   "percent" if c == "crystallinity" else "dimensionless",
            "description": desc, "missing_value": None,
            "available_before_experiment": pre_exp,
            "completeness_optimal": round(float(np.mean([r["features"].get(c) is not None for r in opt])), 4),
            "completeness_pairs": round(float(np.mean([r["features"].get(c) is not None for r in pairs])), 4),
        }
    return {
        "description": ("Input features for the OpenPlastic optimal-pH benchmark. Missing "
                        "values are null and must not be read as zero. The assay pH is "
                        "deliberately NOT a feature: it is the predicted variable (swept "
                        "in the PAZY series; reported in the PlasticDB optima)."),
        "note_on_assay_fields": (
            "method_category, measurement_type and log_time_h describe how the planned "
            "experiment will be run, not its outcome; they are marked "
            "available_before_experiment = false so that models targeting a purely "
            "prospective setting can exclude them."),
        "input_features": fields,
        "targets": {
            "best_ph": {
                "type": "number", "unit": "pH", "dataset": "optimal_ph",
                "description": ("The best pH for the recorded readout: reported by the "
                                "source study (A_reported), or the unique maximum of a "
                                "replicate-averaged activity-vs-pH series with at least "
                                "three distinct pH values (B_plasticdb_series from "
                                "PlasticDB observations, C_pazy_series from PAZY "
                                "sweeps). This is not the true physical optimum."),
            },
            "preferred": {
                "type": "integer", "unit": None, "dataset": "ph_pairs",
                "allowed_values": [1, 2],
                "description": ("Which of ph_1 / ph_2 produced the better degradation "
                                "readout in the same experimental setting. It does not "
                                "imply either value is optimal."),
            },
        },
        "outcome_metadata_not_for_input": [
            "best_ph", "preferred", "tested_ph_values", "label_source",
            "comparison_weight", "optimum_type", "near_tie", "provenance",
        ],
        "identifiers": {
            "id": "Record identifier, unique within a dataset file.",
            "paper_id": "Source publication; the grouping unit for cross-validation.",
            "experiment_id": ("Source experiment: a PlasticDB interaction (A_reported, "
                              "B_plasticdb_series) or one PAZY pH series (C_pazy_series)."),
            "enzyme_id": ("Stable PlasticDB enzyme identifier; joins "
                          "data/features/enzyme_embeddings.parquet. Null for PAZY rows."),
        },
        "sequence_policy": (
            "PAZY payloads carry no sequences. A PAZY row carries enzyme_sequence only "
            "when its normalized protein name matches exactly one PlasticDB protein "
            "sequence within the same DOI (provenance.sequence_source); everything else "
            "is null. No fuzzy matching is used."),
        "recommended_protocol": {
            "prediction_grid": [3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5,
                                8.0, 8.5, 9.0, 9.5, 10.0, 10.5, 11.0],
            "tolerance_ph": 0.5,
            "note": ("Every shipped best_ph lies within 0.5 of a grid point; the grid is "
                     "finalized in the task config (benchmark config, pH task block)."),
        },
    }


def dataset_card(version: str, n_a, n_b, n_c, n_pairs, n_c_pairs, c_primary_pairs,
                 c_secondary_pairs, b_pairs, papers, n_act_pazy, n_act_pdb, b_dup_a,
                 b_top_paper_opt, b_top_paper_pairs, audit, paper_remap) -> str:
    return f"""# Optimal-pH dataset {version} (trial)

Combined complete-source release of the OpenPlastic **optimal pH** task. Independent of
the temperature benchmark: separate files, splits, protocol and leaderboard; no
temperature file is touched. Version 0.x signals trial status. v0.2.0 extends v0.1.0
with (1) condition-matched pH series reconstructed from PlasticDB `observations.csv`
(new `B_plasticdb_series` labels + pairs), (2) PAZY comparisons from ALL eligible
readouts of an experiment (not only the elected primary), and (3) an auxiliary
activity-at-pH export from both databases.

## Sources and label semantics

| label_source | source | rows | semantics |
|---|---|---:|---|
| `A_reported` | PlasticDB 2026.48 (CC BY 4.0), `experiments.properties.optimal_ph` | {n_a} | optimal pH explicitly reported by the study |
| `B_plasticdb_series` | PlasticDB 2026.48 (CC BY 4.0), `observations.csv` condition-matched pH series | {n_b} | unique maximum of replicate-averaged means over >= 3 distinct assay pH values within ONE setting |
| `C_pazy_series` | PAZY (licence undeclared), activity-vs-pH sweeps | {n_c} | unique maximum of replicate-averaged means over >= 3 distinct pH values from ONE experiment (v2 condition-aware standard with pH swept; single assay pH values are never interpreted as optima) |
| pairs | PAZY sweeps + PlasticDB series | {n_pairs} | within-setting preferences; `comparison_weight` normalised so one experiment (PAZY) / one setting (PlasticDB) keeps one vote total |

### PlasticDB series (B_plasticdb_series, new in v0.2.0)

- Mirror of the temperature benchmark's comparable-observation pipeline
  (openplastic/prediction/build_dataset.py): the same 13-type higher-is-better readout
  allowlist (monomer_released, weight_loss, activity_detected, ...), the same
  comparable group (paper | readout | unit | effective time), and the same setting key
  (group x interaction x assay temperature x substrate_form x method_category) - with
  assay pH as the SWEPT variable. Unrelated experiments are never merged.
- Per-(setting, pH) cell values are replicate-AVERAGED means. This deliberately deviates
  from the temperature pipeline's per-cell max, which is replicate-count biased (the max
  of n replicates grows with n, favouring the pH value that happens to have more
  replicates in a pairwise comparison).
- Optima require >= 3 distinct pH values and a UNIQUE maximum; boundary maxima are
  included and flagged `optimum_type` (matching the C_pazy_series standard; the
  temperature pipeline kept interior peaks only). Near-ties (runner-up within 1 %) are
  flagged. Optima are deduplicated on (interaction_id, best_ph), the temperature
  build_labels rule; pairs are not deduplicated across settings (they are
  within-setting evidence).
- Negative values are excluded as unphysical; experiments whose interaction is missing
  drop out (same attrition as A_reported). {b_dup_a} of the {n_b} B optima re-derive a pH
  that the same interaction also reports as an A optimum; both rows are kept (different
  label semantics, flagged `provenance.cross_source_optimum`), mirroring the
  temperature benchmark, which also keeps A and B rows side by side.
- CONCENTRATION WARNING: the B source is dominated by one systematic screening study -
  paper_1551 (10.1038/s41467-026-78471-3, computational PET-hydrolase design)
  contributes {b_top_paper_opt} of the {n_b} B optima and {b_top_paper_pairs} of the
  {b_pairs} B pairs, mostly 4-point series over 519 designed variants. The paper-macro
  metric weights papers equally, but the micro metrics see this study's label
  distribution.

### PAZY series (C_pazy_series, extended in v0.2.0)

- PAZY experiments group assays that share protein, DOI, temperature, duration, enzyme
  preparation, substrate loading, substrate, material
  form/morphology/particle size/crystallinity/pretreatment and polymer subtype; only pH
  varies. Readouts restricted to a higher-is-better allowlist; qualifier inequalities
  (<, >) excluded; approximate (~) values kept; negative values excluded.
- v0.2.0 exports comparisons from EVERY eligible readout of an experiment
  (`provenance.readout_rank`, rank 1 = the elected primary), not only the primary:
  {n_c_pairs} C pairs ({c_primary_pairs} primary + {c_secondary_pairs} secondary-readout).
  The comparison weight changes from 1/n_pairs_of_primary to
  1/n_pairs_of_experiment so an experiment still carries one vote total. Optima still
  come from the primary readout only.
- Boundary maxima are included and flagged `optimum_type`; near-ties flagged
  `near_tie`. {audit['optimum_types'].get('boundary_low', 0) + audit['optimum_types'].get('boundary_high', 0)}
  of {n_c} PAZY optima are boundary maxima: the true peak may lie outside the swept
  range.

## Auxiliary activity file (ph_activity.jsonl, new in v0.2.0)

Every structurally valid numeric activity measurement at a known assay pH from BOTH
databases, averaged over replicates: {n_act_pazy} PAZY records + {n_act_pdb} PlasticDB
records = {n_act_pazy + n_act_pdb} rows. Single-pH experiments are included. Rows carry
`direction_class`: `higher_is_better` for allowlisted readouts, `direction_unestablished`
for types whose sign convention is not established (categorical activity, kinetic
parameters, material-property changes, ...). These records are AUXILIARY learning
material and provenance; they are never optimal-pH labels, never scored, and never
enter the splits. In v0.2.0 they are used downstream only through the pairwise file
(where direction IS established); a future protocol may admit them as auxiliary
training signal, which would require an evaluator API change and a new protocol
version.

## Provenance and licensing

- PlasticDB release 2026.48, CC BY 4.0 (citation in metadata.json). A- and B-type rows
  trace to `interaction_<n>` ids; features derive from the same pipeline as the
  temperature benchmark.
- PAZY export, schema 4.2, **no licence declaration** - the OpenPlastic licence is NOT
  applied to PAZY-derived rows. Every PAZY row traces to assay ids in
  `ph_assays.jsonl` (provenance preserved verbatim). The complete supplied export is
  included: {audit['optima_on_archived_overlap_assays']} of {n_c} optima and
  {audit['comparisons_on_archived_overlap_assays']} of {n_c_pairs} pairs come from the
  pool the TEMPERATURE benchmark archived under its DOI+polymer overlap policy
  (`in_temperature_overlap`); without them the PAZY contribution would be 8 optima and
  431 pairs - not a benchmark.
- {len(paper_remap)} PAZY-only DOIs were re-mapped onto their PlasticDB paper identities
  where one exists, so both sources share one paper_id per DOI.
- Cross-database duplication is controlled at the paper level (one paper_id per DOI
  across sources) and flagged at the record level (`cross_source_optimum`); the splits
  are paper-grouped, so no paper contributes labels to both sides of a fold.

## Sequences

- A- and B-type rows join `proteins.csv`/`protein_variants.csv` directly by id (the
  temperature benchmark's own mechanism).
- PAZY payloads carry no sequences. A PAZY row carries a sequence only when its
  normalized protein name matches exactly one PlasticDB protein sequence within the same
  DOI (flagged in provenance; no fuzzy matching). Everything else is null.
- Consequence: the task is sequence-optional. Features must not require sequences.

## Known limitations

- {n_a + n_b + n_c} optima over {papers} papers. Label concentration is real: two PAZY
  papers hold ~90 % of the PAZY optima, and paper_1551 dominates the PlasticDB series
  (see above). Per-fold numbers will vary.
- Many PlasticDB pH optima are characterized on model substrates (e.g. pNP esters);
  `provenance.reported_substrate` records the characterized substrate, `plastic` the
  interaction's polymer.
- PlasticDB series inherit the temperature pipeline's setting granularity: buffer is
  NOT part of the setting key (two experiments that differ only in buffer may be merged
  as replicates), and features come from one representative experiment row per setting.
- Tm features: measured values only plus the temperature release's sequence-based
  estimates (joined by enzyme_id); no new imputation was fitted for pH.
- Buffer is free text and heterogeneous.
- PAZY paper_year is unavailable in the export (null; not a model feature).
- PAZY licence undeclared (see above).

## Regeneration

```
python scripts/extract_pazy_ph_labels.py --all-readouts \
    --activity-out dataset/pazy_openplastic_candidate/pazy_ph_activity.jsonl
python scripts/extract_plasticdb_ph_series.py
python scripts/build_ph_dataset.py --version {version}
python scripts/make_ph_splits.py --version {version} --anchor-from v0.1.0
```
"""


# --------------------------------------------------------------------------- main
def main() -> None:
    import argparse
    import collections

    ap = argparse.ArgumentParser(description="Build a pH benchmark dataset version.")
    ap.add_argument("--version", default="v0.2.0")
    args = ap.parse_args()
    version = args.version
    out = HERE / "data" / "dataset" / "ph" / version
    Counter_ = collections.Counter

    E, refs, plastics, prot = load_plasticdb()
    enz = exp.enzyme_index(SRC)
    ident = exp.interaction_identity(SRC)
    tm_rel = tm_from_release()
    esm = esm_from_parquet()
    labels_json = json.load(open(CAND / "ph_series_labels.json"))
    series_json = json.load(open(CAND / "plasticdb_ph_series.json"))

    a_rows, EF = build_a_rows(E, refs, plastics, ident, enz, tm_rel, esm)
    c_rows, c_pair_rows, paper_remap = build_c_and_b_rows(
        labels_json, refs, plastics, prot, a_rows=a_rows)
    b_rows, b_pair_rows, _ = build_b_rows(
        series_json, EF, E, refs, plastics, ident, enz, tm_rel, esm, a_rows,
        pair_id_start=1 + len(c_pair_rows))

    # id space: A ph_optimal_*, B ph_pdb_optimal_*, C ph_pazy_optimal_*; pairs share
    # one ph_pair_* sequence (C first, B continuing it)
    opt_rows = a_rows + b_rows + c_rows
    pair_rows = c_pair_rows + b_pair_rows
    assay_rows = build_assay_rows()
    activity_rows = build_activity_rows()

    papers = sorted({r["paper_id"] for r in opt_rows} | {r["paper_id"] for r in pair_rows})
    all_ph = [r["best_ph"] for r in opt_rows]
    grid = np.arange(3.0, 11.01, 0.5)
    cover = float(np.mean([min(abs(p - g) for g in grid) <= 0.5 for p in all_ph]))

    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "optimal_ph.jsonl", opt_rows)
    write_jsonl(out / "ph_pairs.jsonl", pair_rows)
    write_jsonl(out / "ph_assays.jsonl", assay_rows)
    write_jsonl(out / "ph_activity.jsonl", activity_rows)
    (out / "feature_schema.json").write_text(
        json.dumps(feature_schema(opt_rows, pair_rows), indent=2))
    (out / "dataset_card.md").write_text(dataset_card(
        version=version,
        n_a=len(a_rows), n_b=len(b_rows), n_c=len(c_rows), n_pairs=len(pair_rows),
        n_c_pairs=len(c_pair_rows),
        c_primary_pairs=sum(1 for r in c_pair_rows
                            if r["provenance"].get("readout_rank", 1) == 1),
        c_secondary_pairs=sum(1 for r in c_pair_rows
                              if r["provenance"].get("readout_rank", 1) != 1),
        b_pairs=len(b_pair_rows), papers=len(papers),
        n_act_pazy=sum(1 for r in activity_rows if r["source"] == "pazy"),
        n_act_pdb=sum(1 for r in activity_rows if r["source"] == "plasticdb"),
        b_dup_a=sum(1 for r in b_rows
                    if r["provenance"].get("cross_source_optimum")),
        b_top_paper_opt=Counter_(r["paper_id"] for r in b_rows).most_common(1)[0][1],
        b_top_paper_pairs=Counter_(
            r["paper_id"] for r in b_pair_rows).most_common(1)[0][1],
        audit=labels_json["audit"], paper_remap=paper_remap))

    meta = {
        "dataset_version": version,
        "task": "optimal_ph",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": {
            "name": "PlasticDB", "release": "2026.48",
            "url": "https://v2.plasticdb.org", "licence": "CC BY 4.0",
            "citation": ("Gambarini V, Pantos O, Kingsbury JM, Weaver L, Handley KM, "
                         "Lear G (2022). PlasticDB: a database of microorganisms and "
                         "proteins linked to plastic biodegradation. Database, "
                         "2022:baac008."),
            "labels": ("experiments.properties.optimal_ph (reported optima, "
                       "A_reported) + observations.csv condition-matched pH series "
                       "(B_plasticdb_series, scripts/extract_plasticdb_ph_series.py)"),
        },
        "supplementary_source": {
            "name": "PAZY", "schema_version": "4.2", "licence": None,
            "labels": ("activity-vs-pH sweeps under the v2 condition-aware standard with "
                       "pH swept, comparisons from every eligible readout "
                       "(scripts/extract_pazy_ph_labels.py --all-readouts); the temperature "
                       "benchmark's archived overlap pool is re-included and flagged"),
        },
        "description": (
            f"{version} (trial) - combined complete-source optimal-pH release: "
            f"{len(a_rows)} PlasticDB reported optima (A_reported) + {len(b_rows)} "
            f"PlasticDB series optima (B_plasticdb_series) + {len(c_rows)} PAZY series "
            f"optima (C_pazy_series) + {len(pair_rows)} within-setting pH comparisons "
            f"(PAZY all-readouts + PlasticDB settings) + {len(activity_rows)} auxiliary "
            "activity-at-pH records (ph_activity.jsonl, never labels). Independent of "
            "the temperature task; separate namespace, splits, protocol and leaderboard."),
        "counts": {
            "optimal_records": len(opt_rows),
            "optimal_A_reported": len(a_rows),
            "optimal_B_plasticdb_series": len(b_rows),
            "optimal_C_pazy_series": len(c_rows),
            "pairwise_records": len(pair_rows),
            "pairwise_C_pazy_series": len(c_pair_rows),
            "pairwise_C_primary_readout": sum(
                1 for r in c_pair_rows if r["provenance"].get("readout_rank", 1) == 1),
            "pairwise_C_secondary_readout": sum(
                1 for r in c_pair_rows if r["provenance"].get("readout_rank", 1) != 1),
            "pairwise_B_plasticdb_series": len(b_pair_rows),
            "assay_records": len(assay_rows),
            "activity_records": len(activity_rows),
            "activity_pazy": sum(1 for r in activity_rows if r["source"] == "pazy"),
            "activity_plasticdb": sum(1 for r in activity_rows
                                      if r["source"] == "plasticdb"),
            "activity_direction_unestablished": sum(
                1 for r in activity_rows if r["direction_class"] == "direction_unestablished"),
            "papers_optimal": len({r["paper_id"] for r in opt_rows}),
            "papers_pairs": len({r["paper_id"] for r in pair_rows}),
            "papers_union": len(papers),
            "papers_in_both": len({r["paper_id"] for r in opt_rows} &
                                  {r["paper_id"] for r in pair_rows}),
            "optima_with_sequence": sum(1 for r in opt_rows if r.get("enzyme_sequence")),
            "best_ph_grid_coverage_within_0.5": round(cover, 4),
        },
        "files": {},
    }
    for f in ["optimal_ph.jsonl", "ph_pairs.jsonl", "ph_assays.jsonl",
              "ph_activity.jsonl", "feature_schema.json"]:
        meta["files"][f] = {"sha256": sha256(out / f), "bytes": (out / f).stat().st_size}
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))

    print(f"optimal_ph.jsonl   {len(opt_rows):>6,} records "
          f"(A {len(a_rows)}, B {len(b_rows)}, C {len(c_rows)})")
    print(f"ph_pairs.jsonl     {len(pair_rows):>6,} records "
          f"(C {len(c_pair_rows)} [primary "
          f"{meta['counts']['pairwise_C_primary_readout']} / secondary "
          f"{meta['counts']['pairwise_C_secondary_readout']}], B {len(b_pair_rows)})")
    print(f"ph_assays.jsonl    {len(assay_rows):>6,} assays")
    print(f"ph_activity.jsonl  {len(activity_rows):>6,} auxiliary activity records")
    print(f"papers: {len(papers)} union, {meta['counts']['papers_in_both']} in both files")
    print(f"optima with sequence: {meta['counts']['optima_with_sequence']}")
    print(f"grid coverage (|best_ph - grid| <= 0.5): {cover:.3f}")
    hist = collections.Counter(round(p * 2) / 2 for p in all_ph)
    print("best_ph histogram (0.5 bins):", dict(sorted(hist.items())))
    macro = {"acidic <=6.5": (None, 6.5), "near_neutral 6.5-7.5": (6.5, 7.5),
             "mildly_alkaline 7.5-8.5": (7.5, 8.5), "alkaline >=8.5": (8.5, None)}
    for name, (lo, hi) in macro.items():
        sel = [r for r in opt_rows
               if (lo is None or r["best_ph"] > lo) and (hi is None or r["best_ph"] <= hi)]
        print(f"  macro group {name}: n={len(sel)}, "
              f"papers={len({r['paper_id'] for r in sel})}")


if __name__ == "__main__":
    main()
