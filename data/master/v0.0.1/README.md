# Unified master dataset v0.0.1

This directory is the unified OpenPlastic master dataset. It is assembled from the
already validated PlasticDB + PAzY releases; it does not re-extract records and never
modifies a historical dataset, split, result or run.

## Sources

| Task | Release | Label records |
|---|---|---:|
| temperature | `data/dataset/v0.0.1` | 13,728 |
| pH | `data/dataset/ph/v0.2.0` | 23,426 |
| degradation | `data/dataset/biodegradation/v0.1.0` | 5,243 |

All source file hashes are recorded in `metadata.json` and `database/sources.jsonl`
and were verified before the build.

## Layout

| Path | Contents |
|---|---|
| `database/papers.jsonl` | canonical paper table keyed by DOI; `is_benchmark_paper` separates label-bearing papers from evidence-only papers |
| `database/experiments.jsonl` | experiment rollup; `label_status` marks any task label and `optimum_status` marks optimum labels; absent labels are `null`, never zero |
| `database/labels.jsonl` | every optimal, pairwise and degradation label record, with source file/line and provenance |
| `database/evidence.jsonl` | auxiliary PAzY assay/activity records and degradation exclusions, kept as unlabelled evidence |
| `views/` | benchmark-ready temperature, pH and degradation views (same record schemas as the source releases) |
| `splits/cross_paper.json` | one paper-level split shared by all three views |

The pH source records retain their archival `feature_schema.json`; model inputs must
follow the current buffer-free contract in `views/ph/model_feature_schema.json`
(copied from `configs/ph_feature_schema.json`).

## Label counts

- **Temperature:** 925 optima, 12,803 pairwise comparisons.
- **pH:** 1,983 optima, 21,443 pairwise comparisons.
- **Degradation:** 5,243 measurements: 2,151 mass loss, 1,782 depolymerization, 1,310 conversion.

The master contains **1,148 papers** (554 with benchmark
labels and 594 evidence-only) and **5,766
experiments**. The shared split covers the 554 benchmark papers
over 3 repeats x 5 folds.

## Missing labels and provenance

A missing label stays missing: experiments without a temperature optimum have
`temperature_optima_c: null`, experiments without a pH optimum have `ph_optima: null`,
and degradation endpoints are `null` when not measured. Nothing is zero-filled.
`database/evidence.jsonl` retains auxiliary records that never became labels with
`has_label: false` and a source pointer.

Paper identity is the normalized DOI. Canonical ids reuse the temperature/pH release
ids (`paper_NNNN`, `paper_pazy_NNN`); degradation-only DOIs become `doi:<doi>`. When a
view row's original paper id differs, `source_paper_id` keeps it.

## Historical data

The published datasets under `data/dataset/`, the 51 legacy runs under `runs/legacy/`
and every file under `results/` are unchanged. The builder verifies those hashes on
every run.

## Regeneration

```bash
.venv/bin/python scripts/build_data.py
```

Dataset versions are immutable once published. During development only, rebuilding the
same version requires `--force`.
