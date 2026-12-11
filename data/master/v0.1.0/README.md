# Data 2.1 master dataset

`data/master/v0.1.0` is the additive, quality-corrected successor to Data 2.0
(`data/master/v0.0.1`). Data 2.0, every published result and every model stay
frozen and untouched.

## Getting the full tree

The complete tree is ~419 MB of uncompressed JSONL, so it is published as a
compressed release asset instead of Git history. From the repository root:

```bash
.venv/bin/python scripts/fetch_data_2_1.py
```

The script downloads `data-2.1-v0.1.0.tar.gz`, verifies the SHA-256 recorded in
`data/master/v0.1.0.release.json`, and extracts `data/master/v0.1.0/`. Add
`--keep-archive PATH` to keep the verified archive. `metadata.json` records the
SHA-256 and byte size of every file in the tree.

## What changed

- **Conditions recovered.** PlasticDB temperature, pH, time, buffer, substrate
  form, crystallinity, molecular weight and mass are joined from the hash-verified
  2026.48 CSV release. PAzY degradation conditions are joined from
  `data/dataset/ph/v0.2.0/ph_assays.jsonl`.
- **Identities standardised.** Polymer labels are mapped to the PlasticDB
  plastics vocabulary (class, kind, parent); enzyme identities are canonicalised
  by exact sequence hash.
- **Features enriched.** Exact-sequence ESM vectors are filled across tasks;
  sequence composition, molecular weight, GRAVY, aromaticity, aliphatic index,
  isoelectric point and net charge are computed from the sequence.
- **Labels audited, not deleted.** Candidate duplicate and conflicting contexts are
  flagged and written to `database/label_conflicts.jsonl` and
  `database/label_duplicates.jsonl`. Boundary and pair-endpoint optima are flagged
  separately. Every valid record is retained: the coarse `experiment_uid` cannot
  distinguish independent replicates from repeated extractions, so dropping them
  would remove valid labels and break comparability with Data 2.0. Pair weights
  and label values are left exactly as published.
- **Provenance is field-level.** Every non-null condition points to the source
  file, record and field, plus any unit conversion.

## Counts

| Task | Before (Data 2.0) | After (Data 2.1) | Records excluded |
|---|---:|---:|---:|
| temperature | 13,728 | 13,728 | 0 |
| pH | 23,426 | 23,426 | 0 |
| degradation | 5,243 | 5,243 | 0 |

The shared split covers **554 papers** over
3 repeats x 5 folds and preserves
every Data 2.0 assignment for papers present in both versions.

## Layout

| Path | Contents |
|---|---|
| `database/labels.jsonl` | every source label with enrichment, `view_status`, `canonical_record_id` and quality flags |
| `database/label_conflicts.jsonl` | candidate conflicting groups, all retained |
| `database/label_duplicates.jsonl` | candidate duplicate groups, all retained |
| `database/papers.jsonl` | canonical papers with DOI metadata and view counts |
| `database/experiments.jsonl` | experiment rollup with conditions and view status |
| `database/polymer_vocabulary.jsonl` | standardised polymer vocabulary |
| `database/sources.jsonl` | every source file with SHA-256 |
| `views/` | benchmark-ready temperature, pH and degradation views |
| `views/*/view_exclusions.jsonl` | empty by policy; kept for downstream compatibility |
| `views/*/feature_schema.json` | Data 2.1 feature contract and coverage |
| `splits/cross_paper.json` | one shared paper-level split |
| `reports/data_2_1_audit.{json,md}` | before/after counts, coverage, missingness, duplicates and unresolved issues |

## Important boundaries

- Conditions are **metadata** in the temperature and pH views; the assay
  temperature is never a temperature-task feature and the assay pH is never a
  pH-task feature. The legacy model contracts remain valid.
- Degradation exposes conditions as optional enriched features; the published
  `biodegradation_v0.2` model contract is unchanged until a future protocol
  version opts in.
- Missing values are `null`, never zero.
- 533 evidence-only PAzY papers still have no DOI. They remain evidence-only;
  no label was invented for them.

## Regeneration

```bash
.venv/bin/python scripts/build_data_2_1.py
```

The raw PlasticDB CSV directory is a local restore of
`OpenPlastic@368a27f:dataset`; all seven hashes match the degradation release
metadata. It is ignored by git and can be recreated from that commit.
