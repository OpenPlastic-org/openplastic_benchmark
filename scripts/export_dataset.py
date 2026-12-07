"""Export the benchmark datasets from the OpenPlastic modelling repository.

Reads the real, curated records produced by `openplastic/prediction/build_dataset.py`
(derived from PlasticDB release 2026.48, CC BY 4.0) and writes them in the benchmark's
canonical JSON Lines form. Nothing is invented here: every record corresponds to a real
published experiment, and features that the source does not provide are written as null
rather than filled in.

    python scripts/export_dataset.py --source ../openplastic --version v1.0

Outputs under dataset/<version>/:
    optimal_temperature.jsonl   one reported best temperature per setting
    temperature_pairs.jsonl     one "T1 beat T2" comparison per row
    feature_schema.json         machine-readable description of every field
    metadata.json               provenance, checksums, counts
    README.md                   how the records were derived
and under features/:
    enzyme_embeddings.parquet   ESM-2 components, indexed by enzyme_id
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]

# Features the model may use. Everything here is known BEFORE the experiment is run,
# except the assay-description fields noted in the schema (method/readout/duration),
# which describe how the experiment will be carried out rather than its outcome.
ESM_PREFIXES = ("esm_pc", "esm_dpc", "esm_delta_norm")
IDENTITY_COLS = ["interaction_id", "paper_id"]


def clean_seq(s: Any) -> str | None:
    return re.sub(r"[^A-Z]", "", str(s).upper()) if isinstance(s, str) else None


def jsonable(v: Any) -> Any:
    """numpy/pandas scalars to plain JSON, NaN to null (never to zero)."""
    if v is None:
        return None
    if isinstance(v, (np.floating, float)):
        return None if pd.isna(v) else round(float(v), 6)
    if isinstance(v, (np.integer, int)):
        return int(v)
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, str):
        return v
    if pd.isna(v):
        return None
    return str(v)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit(repo: Path) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


def load_source(source: Path):
    out = source / "prediction" / "out"
    labels = pd.read_parquet(out / "labels.parquet").reset_index(drop=True)
    pairs = pd.read_parquet(out / "pairs.parquet").reset_index(drop=True)
    spec = json.loads((out / "feature_schema.json").read_text()) if (
        out / "feature_schema.json").exists() else json.loads(
        (out / "feature_spec.json").read_text())
    return labels, pairs, spec


def enzyme_index(source: Path) -> pd.DataFrame:
    """Stable enzyme ids keyed on (kind, source id), carrying the sequence."""
    W = pd.read_csv(source / "data/dataset/proteins.csv", low_memory=False)
    V = pd.read_csv(source / "data/dataset/protein_variants.csv", low_memory=False)
    rows = []
    for r in W[W["kind"] == "wild_type"].itertuples():
        rows.append({"key": ("w", r.id), "enzyme_id": f"wt_{r.id:05d}",
                     "accession": r.accession, "name": r.name, "kind": "wild_type",
                     "sequence": clean_seq(r.sequence),
                     "source_organism": r.source_microorganism
                     if isinstance(r.source_microorganism, str) else None})
    for r in V.itertuples():
        rows.append({"key": ("v", r.id), "enzyme_id": f"var_{r.id:05d}",
                     "accession": r.accession, "name": r.variant_name, "kind": "variant",
                     "sequence": clean_seq(r.sequence), "source_organism": None})
    return pd.DataFrame(rows)


def interaction_identity(source: Path) -> pd.DataFrame:
    """interaction_id -> enzyme / organism identity, from the source interactions table."""
    I = pd.read_csv(source / "data/dataset/interactions.csv")
    M = pd.read_csv(source / "data/dataset/microorganisms.csv", low_memory=False)[["id", "name"]]
    M = M.rename(columns={"id": "credited_microorganism_id", "name": "organism_name"})
    d = I[["id", "protein_id", "protein_variant_id", "credited_microorganism_id",
           "strain_designation", "plastic_id"]].rename(columns={"id": "interaction_id"})
    return d.merge(M, on="credited_microorganism_id", how="left")


def build_records(df: pd.DataFrame, kind: str, feat_cols: list[str],
                  ident: pd.DataFrame, enz: pd.DataFrame, plastics: pd.DataFrame,
                  refs: pd.DataFrame) -> list[dict]:
    key_w = dict(zip(enz[enz["kind"] == "wild_type"]["key"].map(lambda k: k[1]),
                     enz[enz["kind"] == "wild_type"]["enzyme_id"]))
    key_v = dict(zip(enz[enz["kind"] == "variant"]["key"].map(lambda k: k[1]),
                     enz[enz["kind"] == "variant"]["enzyme_id"]))
    seq_of = dict(zip(enz["enzyme_id"], enz["sequence"]))
    ident = ident.set_index("interaction_id")
    doi_of = dict(zip(refs["id"], refs["doi"]))
    year_of = dict(zip(refs["id"], refs["year"]))
    plastic_full = {}
    for pr_ in plastics.itertuples():
        if isinstance(pr_.abbreviation, str) and isinstance(pr_.full_name, str):
            plastic_full.setdefault(pr_.abbreviation, pr_.full_name)

    records = []
    for i, r in enumerate(df.itertuples(index=False), start=1):
        row = r._asdict()
        iid = row["interaction_id"]
        info = ident.loc[iid] if iid in ident.index else None

        enzyme_id, sequence, organism = None, None, None
        if info is not None:
            vid, pid = info["protein_variant_id"], info["protein_id"]
            if pd.notna(vid):
                enzyme_id = key_v.get(int(vid))
            elif pd.notna(pid):
                enzyme_id = key_w.get(int(pid))
            organism = info["organism_name"] if isinstance(info["organism_name"], str) else None
            sequence = seq_of.get(enzyme_id)

        rec: dict[str, Any] = {
            "id": f"{'optimal' if kind == 'optimal' else 'pair'}_{i:06d}",
            "paper_id": f"paper_{int(row['paper_id']):04d}",
            "doi": doi_of.get(row["paper_id"]) if isinstance(
                doi_of.get(row["paper_id"]), str) else None,
            "paper_year": jsonable(year_of.get(row["paper_id"])),
            "experiment_id": f"interaction_{int(iid):06d}" if pd.notna(iid) else None,
            "enzyme_id": enzyme_id,
            "enzyme_sequence": sequence,
            "organism": organism,
            "polymer": row.get("plastic") if isinstance(row.get("plastic"), str) else None,
            "polymer_full_name": plastic_full.get(row.get("plastic")),
            "features": {c: jsonable(row.get(c)) for c in feat_cols},
        }
        if kind == "optimal":
            rec["best_temperature"] = jsonable(row["topt"])
            # Deliberately null in v1.0: the temperatures an author chose to test
            # bracket the answer, so exposing them as input would leak the target.
            rec["tested_temperatures"] = None
            rec["label_source"] = row["source"]    # A_reported | B_sweep
        else:
            t1, t2 = jsonable(row["T_win"]), jsonable(row["T_lose"])
            # Alternate the stored order so `preferred` is not always 1.
            if i % 2 == 0:
                rec.update(temperature_1=t2, temperature_2=t1, preferred=2)
            else:
                rec.update(temperature_1=t1, temperature_2=t2, preferred=1)
            rec["comparison_weight"] = jsonable(row["weight"])
        records.append(rec)
    return records


def write_jsonl(path: Path, records: list[dict]) -> None:
    with open(path, "w") as fh:
        for r in records:
            fh.write(json.dumps(r, separators=(",", ":"), sort_keys=False) + "\n")


FEATURE_DOCS = {
    "actor_type": ("categorical", None, "Whether the tested agent is a wild-type enzyme, an engineered variant, or a whole organism."),
    "experimental_system": ("categorical", None, "Cell-free purified enzyme versus a whole living organism."),
    "enzyme_preparation": ("categorical", None, "How the enzyme was prepared (purified, crude extract, immobilised, ...)."),
    "family": ("categorical", None, "Parent protein group; rare groups are collapsed into 'other'."),
    "plastic": ("categorical", None, "Polymer abbreviation; rare polymers are collapsed into 'other'."),
    "substrate_form": ("categorical", None, "Physical form of the polymer substrate (film, powder, emulsion, ...)."),
    "method_category": ("categorical", None, "Assay family used to measure degradation."),
    "measurement_type": ("categorical", None, "The specific readout recorded."),
    "domain": ("categorical", None, "Taxonomic domain of the source organism."),
    "phylum": ("categorical", None, "Taxonomic phylum of the source organism."),
    "genus": ("categorical", None, "Taxonomic genus of the source organism; rare genera collapsed into 'other'."),
    "ph": ("number", "pH units", "Assay pH."),
    "log_time_h": ("number", "log(1 + hours)", "Natural log of assay duration in hours."),
    "crystallinity": ("number", "percent", "Crystallinity of the polymer substrate."),
    "tm_self": ("number", "degrees Celsius", "Measured melting temperature of this protein."),
    "tm_parent": ("number", "degrees Celsius", "Measured melting temperature of the parent wild type."),
    "tm_filled": ("number", "degrees Celsius", "tm_self, else tm_parent, else a sequence-based estimate."),
    "tm_known": ("number", "0 or 1", "1 when tm_filled is a measured value, 0 when estimated."),
    "n_mutations": ("number", "count", "Number of point mutations relative to the parent."),
    "seq_len": ("number", "residues", "Protein sequence length."),
    "thermo_lineage": ("number", "0 or 1", "1 when the source organism's lineage contains 'therm'."),
}


def feature_schema(feat_cols: list[str], labels: pd.DataFrame,
                   pairs: pd.DataFrame) -> dict:
    fields = {}
    for c in feat_cols:
        if c.startswith(ESM_PREFIXES):
            kind, unit = "number", "dimensionless"
            if c.startswith("esm_dpc"):
                desc = ("Principal component of the variant-minus-parent ESM-2 embedding "
                        "shift; 0 for wild types.")
            elif c == "esm_delta_norm":
                desc = "Magnitude of the variant-minus-parent ESM-2 embedding shift."
            else:
                desc = "Principal component of the mean-pooled ESM-2 (35M) sequence embedding."
            pre_exp = True
        else:
            kind, unit, desc = FEATURE_DOCS.get(c, ("number", None, ""))
            pre_exp = c not in ("method_category", "measurement_type", "log_time_h")
        col = labels[c]
        entry: dict[str, Any] = {
            "type": kind,
            "unit": unit,
            "description": desc,
            "missing_value": None,
            "available_before_experiment": pre_exp,
            "completeness_optimal": round(float(col.notna().mean()), 4),
            "completeness_pairs": round(float(pairs[c].notna().mean()), 4),
            "provenance": ("Derived from PlasticDB release 2026.48 by "
                           "openplastic/prediction/build_dataset.py"),
        }
        if kind == "categorical":
            entry["allowed_values"] = sorted(
                set(col.dropna().astype(str)) | set(pairs[c].dropna().astype(str)))
        fields[c] = entry
    return {
        "description": ("Input features for the OpenPlastic temperature benchmark. "
                        "Missing values are null and must not be read as zero."),
        "note_on_assay_fields": (
            "method_category, measurement_type and log_time_h describe how the planned "
            "experiment will be run, not its outcome. They are provided because they are "
            "known when an experiment is designed, but they are marked "
            "available_before_experiment = false so that models targeting a purely "
            "prospective setting can exclude them."),
        "input_features": fields,
        "targets": {
            "best_temperature": {
                "type": "number", "unit": "degrees Celsius", "dataset": "optimal_temperature",
                "description": ("The best temperature REPORTED in the source study: either a "
                                "stated optimum or the peak of a temperature sweep that "
                                "tested both a lower and a higher temperature. This is not "
                                "the true physical optimum."),
            },
            "preferred": {
                "type": "integer", "unit": None, "dataset": "temperature_pairs",
                "allowed_values": [1, 2],
                "description": ("Which of temperature_1 / temperature_2 produced the better "
                                "degradation readout in the same experimental setting. It "
                                "does not imply either value is optimal."),
            },
        },
        "outcome_metadata_not_for_input": [
            "best_temperature", "preferred", "tested_temperatures", "label_source",
            "comparison_weight",
        ],
        "identifiers": {
            "id": "Record identifier, unique within a dataset file.",
            "paper_id": "Source publication; the grouping unit for cross-validation.",
            "experiment_id": "Source interaction: one actor tested on one polymer in one paper.",
            "enzyme_id": "Stable enzyme identifier; joins features/enzyme_embeddings.parquet.",
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="../openplastic",
                    help="clone of the OpenPlastic modelling repository")
    ap.add_argument("--version", default="v1.0")
    args = ap.parse_args()

    source = Path(args.source).resolve()
    if not (source / "prediction" / "out" / "labels.parquet").exists():
        sys.exit(f"no built datasets under {source}/prediction/out — run build_dataset.py there first")

    labels, pairs, spec = load_source(source)
    feat_cols = list(spec["categorical"]) + list(spec["numeric"])
    enz = enzyme_index(source)
    ident = interaction_identity(source)
    plastics = pd.read_csv(source / "data/dataset/plastics.csv")
    refs = pd.read_csv(source / "data/dataset/references.csv", low_memory=False)[["id", "doi", "year"]]

    opt = build_records(labels, "optimal", feat_cols, ident, enz, plastics, refs)
    prs = build_records(pairs, "pair", feat_cols, ident, enz, plastics, refs)

    ddir = HERE / "data" / "dataset" / args.version
    ddir.mkdir(parents=True, exist_ok=True)
    write_jsonl(ddir / "optimal_temperature.jsonl", opt)
    write_jsonl(ddir / "temperature_pairs.jsonl", prs)
    (ddir / "feature_schema.json").write_text(
        json.dumps(feature_schema(feat_cols, labels, pairs), indent=2))

    # Embeddings live apart from the records, indexed by enzyme_id.
    fdir = HERE / "data" / "features"
    fdir.mkdir(exist_ok=True)
    emb_cols = [c for c in feat_cols if c.startswith(ESM_PREFIXES)]
    seen, rows = set(), []
    for rec in opt + prs:
        eid = rec["enzyme_id"]
        if eid and eid not in seen:
            seen.add(eid)
            rows.append({"enzyme_id": eid, **{c: rec["features"][c] for c in emb_cols}})
    pd.DataFrame(rows).to_parquet(fdir / "enzyme_embeddings.parquet", index=False)

    meta = {
        "dataset_version": args.version,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": {
            "name": "PlasticDB", "release": "2026.48",
            "url": "https://v2.plasticdb.org", "licence": "CC BY 4.0",
            "citation": ("Gambarini V, Pantos O, Kingsbury JM, Weaver L, Handley KM, "
                         "Lear G (2022). PlasticDB: a database of microorganisms and "
                         "proteins linked to plastic biodegradation. Database, "
                         "2022:baac008."),
            "builder_repo_commit": git_commit(source),
        },
        "counts": {
            "optimal_records": len(opt),
            "pairwise_records": len(prs),
            "papers_optimal": int(labels["paper_id"].nunique()),
            "papers_pairs": int(pairs["paper_id"].nunique()),
            "papers_union": int(len(set(labels["paper_id"]) | set(pairs["paper_id"]))),
            "papers_in_both": int(len(set(labels["paper_id"]) & set(pairs["paper_id"]))),
            "enzymes": len(seen),
            "polymers": int(labels["plastic"].nunique()),
        },
        "files": {},
    }
    for f in ["optimal_temperature.jsonl", "temperature_pairs.jsonl", "feature_schema.json"]:
        meta["files"][f] = {"sha256": sha256(ddir / f), "bytes": (ddir / f).stat().st_size}
    meta["files"]["../../features/enzyme_embeddings.parquet"] = {
        "sha256": sha256(fdir / "enzyme_embeddings.parquet"),
        "bytes": (fdir / "enzyme_embeddings.parquet").stat().st_size}
    (ddir / "metadata.json").write_text(json.dumps(meta, indent=2))

    print(f"optimal_temperature.jsonl  {len(opt):>6,} records")
    print(f"temperature_pairs.jsonl    {len(prs):>6,} records")
    print(f"enzyme_embeddings.parquet  {len(rows):>6,} enzymes x {len(emb_cols)} components")
    print(f"papers: {meta['counts']['papers_union']} union, "
          f"{meta['counts']['papers_in_both']} appear in both datasets")


if __name__ == "__main__":
    main()
