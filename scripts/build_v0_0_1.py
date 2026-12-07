"""Build dataset v0.0.1 (PAZy-expanded, condition-aware v2 standard; TRIAL release).

v0.0.1 is a trial-run designation: the PAZy expansion is published under a 0.x
version to signal that it is not yet a stable release. It extends the frozen
v1.0.1-prepazy corpus and supersedes no published version.

v0.0.1 = PlasticDB-derived v1.0.1-prepazy corpus (899 optima + 12,418 comparisons,
byte-content identical) + ALL validated PAZY activity-series labels under the v2
condition-aware extraction standard (scripts/extract_pazy_labels_v2.py):

  - optimal_temperature.jsonl: 899 published optima (identical) + 26 v2 series
    optima (label_source C_pazy_series), including series from 8 PAZY-only papers
    outside the previous benchmark paper universe;
  - temperature_pairs.jsonl: 12,418 published comparisons (identical) + 385 v2
    series comparisons (comparison_weight = 1/n_pairs per experiment, the
    benchmark's per-experiment normalization);
  - pazy_assays.jsonl, combined.jsonl (extended with provenance records),
    feature_schema.json (completeness recomputed), metadata.json (with a sha256
    file manifest), README.md.

v2 SUPERSEDES the v1 PAZY labels of v1.0.1 rather than adding to them: v1.0.1's
4 C_pazy_series optima / 26 comparisons were extracted under a looser experiment
definition that merged unrelated condition fingerprints, which manufactured two
boundary maxima (paper_0405 peak 50 C -> v2 interior peak 60 C; paper_0570 peak
30 C -> v2 interior peak 37 C). Layering v2 labels on top of v1.0.1 would
double-count those experiments, so v0.0.1 is built from the pre-PAZy archive with
exactly one PAZY standard. The published v1.0.1 release, its splits and its
results remain frozen and untouched.

The paper set grows (8 new PAZY-only papers, ids paper_pazy_001..008, paper_year
null - unavailable in the PAZY export; paper_year is not a model feature), so
cross_paper splits are regenerated deterministically for v0.0.1 via
scripts/make_splits.py --version v0.0.1. Protocol v1.0 is untouched; series label
temperatures are kept verbatim (off-grid values included, as in v1.0.1).

    python scripts/build_v0_0_1.py
"""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CAND = ROOT / "data/dataset/pazy_openplastic_candidate"
OUT = ROOT / "data/dataset/v0.0.1"
SRC = ROOT / "data/dataset/v1.0.1-prepazy"


def write_lines(path: Path, rows) -> None:
    with path.open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2) + "\n")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


README = """# Dataset v0.0.1 (trial release)

v0.0.1 is a **trial-run designation** (0.x = not yet a stable release): it
extends the PlasticDB-derived v1.0.1-prepazy corpus with **all validated
PAZY temperature-series labels** under a condition-aware (v2) extraction standard,
including series from PAZY-only papers outside the previous benchmark paper
universe. Scoring protocol remains v1.0. All earlier releases, splits and results
are unchanged and frozen.

| File | Records | Use |
|---|---:|---|
| optimal_temperature.jsonl | {n_opt} | Scored optimum labels ({n_src_opt} inherited + {n_new_opt} PAZY series) |
| temperature_pairs.jsonl | {n_pairs} | Scored temperature preferences ({n_src_pairs} inherited + {n_new_pairs} PAZY series) |
| pazy_assays.jsonl | 1,489 | Supplementary assays, not benchmark labels |
| combined.jsonl | typed union | Includes provenance for every derived label |

## What changed vs v1.0.1

- **Paper universe restriction removed**: PAZY series whose DOI does not belong to
  a benchmark paper now enter as new paper identities `paper_pazy_001..{n_new_papers:03d}`
  (paper_year is unavailable in the PAZY export and left null; it is not a model
  feature). Benchmark-paper series reuse their existing `paper_id`.
- **Stricter experiment definition**: an experiment is one (protein, DOI, pH,
  duration, enzyme preparation, substrate loading, substrate, material
  form/morphology/particle size/crystallinity/pretreatment, polymer subtype)
  temperature series. Unrelated experiments are never merged merely because
  protein, DOI, metric and unit agree — v1's looser grouping merged condition
  fingerprints (67 of 320 numeric series) and analytes (132 of 340).
- **One experiment, one label set**: co-product readouts (e.g. MHET/TPA/total,
  mass loss + product concentration) of one experiment are deduplicated; labels
  come from a deterministically elected primary readout, with all readout peaks
  and their agreement recorded in `combined.jsonl` provenance.
- **Direction audit**: only metric types in an explicit higher-is-better allowlist
  (specific/relative activity, product concentration/amount/release rate,
  conversion, mass loss, MW reduction, product-coupled fluorescence) are usable;
  `other` metrics are excluded as direction-ambiguous. Inequality qualifiers
  (`<`, `>`) and negative values are excluded; `~` (approximate) values are kept.
- **Optimum standard**: >= 3 distinct temperatures, replicates averaged, unique
  exact maximum; boundary maxima included and flagged (`optimum_type` in
  provenance); exact ties yield no optimum.
- **Corrections of v1.0.1 PAZY labels** (v1.0.1 itself stays frozen): v1 merged
  unrelated experiments, manufacturing two boundary maxima — paper_0405 peak
  50 °C is corrected to the interior peak 60 °C, paper_0570 peak 30 °C to the
  interior peak 37 °C. v0.0.1 carries only the v2 labels.

## Limitations of the inherited labels (documented, not silently modified)

- PlasticDB-derived `A_reported`/`B_sweep` rows carry no `tested_temperatures`;
  their optimum definition is inherited verbatim from v1.0.
- PAZY series temperatures are kept verbatim, so series labels can sit off the
  20–90 °C recommendation grid (as in v1.0.1, e.g. 37 °C, 65 °C); predictions are
  scored on the grid with the protocol tolerance.
- The {n_new_papers} new papers have no `paper_year` (unavailable in the PAZY export).
- The PAZY export has no licence declaration; the OpenPlastic licence is not
  applied to PAZY-derived content.
- Condition components missing from PAZY curation form their own experiment
  groups rather than wildcard-matching: possibly-identical experiments may stay
  split when curation is incomplete (conservative; never merged).

## Regeneration

```
python scripts/extract_pazy_labels_v2.py
python scripts/build_v0_0_1.py
python scripts/make_splits.py --version v0.0.1
python scripts/make_statistics.py --version v0.0.1
```

The builder refuses to overwrite an existing release. `metadata.json` carries the
sha256 manifest of every shipped file.
"""


def build() -> None:
    labels = json.loads((CAND / "pazy_series_labels_v2.json").read_text())
    new_opt = labels["series_optima"]
    new_pairs = labels["series_comparisons"]
    new_paper_map = labels["new_paper_map"]
    audit = labels["audit"]

    src_opt = [json.loads(l) for l in (SRC / "optimal_temperature.jsonl").open()]
    src_pairs = [json.loads(l) for l in (SRC / "temperature_pairs.jsonl").open()]
    assert len(src_opt) == 899 and len(src_pairs) == 12418, (len(src_opt), len(src_pairs))
    known_papers = {r["paper_id"] for r in src_opt} | {r["paper_id"] for r in src_pairs}
    known_dois = {(r.get("doi") or "").strip().lower()
                  for r in src_opt + src_pairs if r.get("doi")}
    known_experiments = {r["experiment_id"] for r in src_opt + src_pairs}

    opt_rows = []
    for i, r in enumerate(sorted(new_opt, key=lambda x: x["experiment_id"]), 1):
        doi = r["provenance"]["doi_normalized"]
        assert r["paper_id"] in known_papers or r["paper_id"] in new_paper_map.values()
        if not r["paper_id"].startswith("paper_pazy"):
            assert doi in known_dois, f"benchmark-paper label with unknown DOI {doi}"
        assert r["experiment_id"] not in known_experiments
        opt_rows.append({
            "id": f"pazy2_optimal_{i:03d}",
            "experiment_id": r["experiment_id"],
            "paper_id": r["paper_id"],
            "paper_year": r["paper_year"],
            "doi": doi,
            "polymer": r["polymer_family"],
            "polymer_full_name": None,
            "organism": None,
            "enzyme_id": None,
            "enzyme_sequence": None,
            "label_source": "C_pazy_series",
            "best_temperature": r["best_temperature"],
            "tested_temperatures": r["provenance"]["experiment_temperatures"],
            "features": {},
        })
    pair_rows = []
    for i, r in enumerate(sorted(new_pairs, key=lambda x: (x["experiment_id"],
                                                           x["temperature_1"],
                                                           x["temperature_2"])), 1):
        doi = r["provenance"]["doi_normalized"]
        assert r["paper_id"] in known_papers or r["paper_id"] in new_paper_map.values()
        assert r["experiment_id"] not in known_experiments
        pair_rows.append({
            "id": f"pazy2_pair_{i:03d}",
            "experiment_id": r["experiment_id"],
            "paper_id": r["paper_id"],
            "paper_year": r["paper_year"],
            "doi": doi,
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

    # every derived row traces to exactly one experiment and one paper identity
    assert len({r["id"] for r in opt_rows + pair_rows}) == len(opt_rows) + len(pair_rows)
    assert all(r["experiment_id"] not in known_experiments for r in opt_rows + pair_rows)
    by_exp_opt = {r["experiment_id"]: r for r in opt_rows}
    for r in pair_rows:
        src = by_exp_opt.get(r["experiment_id"])
        if src:  # an experiment with both labels must state one paper
            assert (src["paper_id"], src["doi"]) == (r["paper_id"], r["doi"])

    all_opt, all_pairs = src_opt + opt_rows, src_pairs + pair_rows

    if OUT.exists():
        raise SystemExit("v0.0.1 already exists; dataset versions are immutable once published")
    OUT.mkdir()

    (OUT / "README.md").write_text(README.format(
        n_opt=len(all_opt), n_src_opt=len(src_opt), n_new_opt=len(opt_rows),
        n_pairs=len(all_pairs), n_src_pairs=len(src_pairs), n_new_pairs=len(pair_rows),
        n_new_papers=len(new_paper_map)))
    write_lines(OUT / "optimal_temperature.jsonl", src_opt + opt_rows)
    write_lines(OUT / "temperature_pairs.jsonl", src_pairs + pair_rows)
    (OUT / "pazy_assays.jsonl").write_bytes((SRC / "pazy_assays.jsonl").read_bytes())

    # combined.jsonl: pre-PAZy published union + provenance records for every derived
    # label (v1.0.1's own derived records are not inherited: its labels are superseded).
    by_exp_pairs = {}
    for r in new_pairs:
        by_exp_pairs.setdefault(r["experiment_id"], []).append(r)
    with (OUT / "combined.jsonl").open("w") as fh:
        for line in (SRC / "combined.jsonl").open():
            fh.write(line if line.endswith("\n") else line + "\n")
        for r in opt_rows:
            src = next(x for x in new_opt if x["experiment_id"] == r["experiment_id"])
            fh.write(json.dumps({
                "id": "pazy2_lbl_" + r["id"], "record_type": "pazy_series_optimum",
                "doi_normalized": r["doi"],
                "polymer_family_for_review": r["polymer"],
                "provenance": {"derived_by": "scripts/build_v0_0_1.py",
                               "extraction": src["provenance"]},
                "data": r,
            }) + "\n")
        for r in pair_rows:
            src = by_exp_pairs[r["experiment_id"]][0]
            fh.write(json.dumps({
                "id": "pazy2_lbl_" + r["id"], "record_type": "pazy_series_comparison",
                "doi_normalized": r["doi"],
                "polymer_family_for_review": r["polymer"],
                "provenance": {"derived_by": "scripts/build_v0_0_1.py",
                               "extraction": src["provenance"]},
                "data": r,
            }) + "\n")

    schema = json.loads((SRC / "feature_schema.json").read_text())
    for key, entry in schema["input_features"].items():
        for label, records in (("optimal", all_opt), ("pairs", all_pairs)):
            entry["completeness_" + label] = round(
                sum(r["features"].get(key) is not None for r in records) / len(records), 4)
    write_json(OUT / "feature_schema.json", schema)

    old = json.loads((SRC / "metadata.json").read_text())
    n_new_papers = len(new_paper_map)
    meta = {
        "dataset_version": "v0.0.1",
        "protocol_version": old["protocol_version"],
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": old.get("source"),
        "supplementary_source": old.get("supplementary_source"),
        "description": (
            "v0.0.1 (trial release designation: the PAZy expansion is published under "
            "a 0.x version to signal trial status; it extends the frozen "
            "v1.0.1-prepazy corpus and supersedes no published version) extends the "
            "PlasticDB-derived v1.0.1-prepazy corpus (899 optima, "
            "12,418 comparisons, byte-content identical) with all PAZY activity-series "
            f"labels validated under the v2 condition-aware standard: {len(opt_rows)} "
            f"series optima and {len(pair_rows)} series comparisons from "
            f"{audit['n_experiments_with_labels']} temperature-series experiments, "
            f"including series from {n_new_papers} PAZY-only papers outside the previous "
            "benchmark paper universe (paper_pazy_001..NNN, paper_year null). An "
            "experiment is one (protein, DOI, pH, duration, enzyme preparation, substrate "
            "loading, substrate, material form/morphology/particle size/crystallinity/"
            "pretreatment, polymer subtype) temperature series; co-product readouts of one "
            "experiment yield one label set from a deterministically elected primary "
            "readout, with secondary-readout agreement recorded. Metric types are "
            "restricted to an explicit higher-is-better allowlist; inequality qualifiers "
            "and negative values are excluded; replicates are averaged; an optimum "
            "requires >= 3 distinct temperatures and a unique maximum; boundary maxima "
            "are included and flagged. Single assay temperatures are never interpreted as "
            "optima. v2 supersedes the v1 PAZY labels of v1.0.1 (4 optima / 26 "
            "comparisons): under v1's looser experiment definition unrelated condition "
            "fingerprints merged, manufacturing two boundary maxima (paper_0405 peak "
            "50 C, corrected to the interior peak 60 C; paper_0570 peak 30 C, corrected "
            "to the interior peak 37 C); v1.0.1 itself remains frozen. Series label "
            "temperatures are kept verbatim (off-grid values included, as in v1.0.1). "
            "The paper set grows, so cross_paper splits are regenerated for v0.0.1 "
            "(scripts/make_splits.py --version v0.0.1); published v1.0.1 splits and "
            "results are unchanged. Protocol v1.0 is untouched. Derived by "
            "scripts/build_v0_0_1.py from scripts/extract_pazy_labels_v2.py output."),
        "counts": {
            "optimal_records": len(all_opt),
            "pairwise_records": len(all_pairs),
            "pazy_series_optima_added": len(opt_rows),
            "pazy_series_comparisons_added": len(pair_rows),
            "pazy_series_experiments": audit["n_experiments_with_labels"],
            "pazy_series_papers_new": n_new_papers,
            "pazy_series_papers_benchmark": audit["n_benchmark_papers_touched"],
            "pazy_supplementary_assays": 1489,
        },
        "extraction_audit": audit,
        "new_paper_map": new_paper_map,
        "provenance": {
            "base": "data/dataset/v1.0.1-prepazy (frozen)",
            "extraction": "scripts/extract_pazy_labels_v2.py",
            "labels": "data/dataset/pazy_openplastic_candidate/pazy_series_labels_v2.json",
        },
    }
    if "licence" in old:
        meta["licence"] = dict(old["licence"])
    write_json(OUT / "metadata.json", meta)

    # sha256 manifest for every shipped file (the evaluator surfaces dataset_sha256)
    files_block = {}
    for name in ("README.md", "combined.jsonl", "feature_schema.json",
                 "optimal_temperature.jsonl", "pazy_assays.jsonl",
                 "temperature_pairs.jsonl"):
        p = OUT / name
        files_block[name] = {"sha256": sha256(p), "bytes": p.stat().st_size}
    emb = ROOT / "data/features/enzyme_embeddings.parquet"
    if emb.exists():
        files_block["../../features/enzyme_embeddings.parquet"] = {
            "sha256": sha256(emb), "bytes": emb.stat().st_size}
    meta["files"] = files_block
    write_json(OUT / "metadata.json", meta)

    print(f"v0.0.1 built: {len(all_opt)} optima ({len(src_opt)} + {len(opt_rows)}), "
          f"{len(all_pairs)} pairs ({len(src_pairs)} + {len(pair_rows)}), "
          f"{n_new_papers} new PAZY papers")


if __name__ == "__main__":
    build()
