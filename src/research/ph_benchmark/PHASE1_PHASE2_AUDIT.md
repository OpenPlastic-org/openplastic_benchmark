# OpenPlastic pH extension — Phase 1 (repository audit) + Phase 2 (pH data audit)

Branch: `feature/optimal-ph-benchmark` · Date: 2026-12-02 · All numbers computed from the
actual repository and raw sources; nothing assumed, nothing fabricated. No files under
`dataset/`, `splits/`, `benchmark/`, `results/` were created or modified.

> **Correction (v2 of this audit).** The first pass reported "PlasticDB: no optimal-pH
> fields" based on a column-*name* scan. That was wrong: PlasticDB carries a structured
> **`optimal_ph`** inside the JSON-valued `experiments.properties` column (495 non-null
> values). Found by grepping file *contents*, after user review flagged the result as
> implausible. Sections 2.1–2.4 below are rewritten; the corrected verdict is that pH
> labels exist in **both** sources, mirroring the temperature benchmark's A/B/C structure.

---

## Phase 1 — repository audit

### Actual current versions (verified, not assumed)

| artifact | versions on disk | notes |
|---|---|---|
| `dataset/` | **v0.0.1** (latest, trial, PAZy-expanded), v1.0.1 (temperature-official), v1.0, v1.0.1-prepazy, `pazy_openplastic_candidate/` (staging + audit) | v0.0.1 published 2026-12-02; CI `configs/config.yaml` still defaults to `dataset_version: v1.0.1`, `protocol_version: v1.0` (frozen, untouched) |
| `splits/` | mirrors datasets (`v0.0.1/cross_paper.json` = deterministic paper-disjoint folds) | |
| `results/` | v0.0.1 (official: CoverageEnsemble 59.876, RegKernel 56.622, Baseline 40.389), v1.0, v1.0.1, v1.0.1-prepazy | leaderboard JSON drives `index.html` (GitHub Pages) |
| raw sources | `../openplastic/` = PlasticDB release 2026.48 (CC BY 4.0), 17 relational CSVs (61,612 experiments, 103,992 observations, 17,371 interactions); PAZY export ingested by `scripts/merge_pazy.py` | |

### The three temperature models

`src/models/baseline_plastic_only` (40.39), `openplastic_reg_kernel` (56.62),
`openplastic_coverage_ensemble_v1_0_1` (59.88, champion). All are `train()`/`predict()`
submissions evaluated by `benchmark/evaluate.py` (3 repeats × 5 paper-disjoint folds).

### Reusable components (verified by reading the code)

| component | location | reuse for pH |
|---|---|---|
| Task config (grid, tolerance, n_recommendations, score weights) | `configs/config.yaml` `[task]` | pattern reuse; pH needs its own task block/namespace — temperature block stays frozen |
| Dataset loading + feature schema semantics | `benchmark/dataset.py`, `dataset/*/feature_schema.json` | direct reuse (loader is task-agnostic JSONL) |
| Cumulative Micro/Macro Top-1/2/3, MAE | `benchmark/metrics.py` | direct reuse in pH units |
| Utility scoring (within-tolerance hit, ordered recommendations) | `benchmark/scoring.py` | direct reuse with pH grid/tolerance |
| Paper-grouped deterministic CV splits + leakage checks | `benchmark/splits.py`, `scripts/make_splits.py` | direct reuse; new pH split files |
| Evaluator (repeats × folds, per-group breakdowns, result JSON schema) | `benchmark/evaluate.py` | parameterize by task |
| Submission validation (fixtures, grid/tolerance checks) | `benchmark/validation.py`, `scripts/validate_submission.py` | parameterize by task |
| PlasticDB export path | `scripts/export_dataset.py` — turns `experiments.properties.optimal_temperature` (+ variant handling) into A_reported labels | **the pH A-labels use the same path reading `optimal_ph`** |
| PAZY label derivation standard | `scripts/extract_pazy_labels_v2.py` — experiment grouping, higher-is-better readout allowlist, primary-readout selection, unique-max optima, boundary/near-tie flags, `comparison_weight = 1/n_pairs` | **the pH builder is this standard with pH as the swept variable** |
| Statistics / leaderboard / result verification / Pages | `scripts/make_statistics.py`, `make_leaderboard.py`, `verify_results.py`, `index.html`, `evaluate.yml`/`publish.yml`/`validate.yml` | clone per task; temperature paths preserved |
| Sequence features | `features/enzyme_embeddings.parquet` (ESM-2 21 comps by enzyme_id), champion `Encoder` | reuse where sequences exist |
| CI job separation (untrusted eval vs trusted publish) | `.github/workflows/evaluate.yml` (two jobs) | preserve structure; add pH matrix |

Not reusable as-is: temperature labels/grids/macro-groups; `combined.jsonl` (no pH labels
derived yet); the assumption that every row has a sequence (false for PAZY-derived rows).

---

## Phase 2 — pH data audit (corrected)

### 2.1 Where pH exists in the sources

**PlasticDB 2026.48 (CC BY 4.0) — `experiments.csv`:**

- `properties` (JSON, 4,191 characterization objects) carries structured
  **`optimal_ph`: 495 non-null numeric values** (range 2.5–11.0, median 8.0) alongside
  `optimal_temperature` (524) — the same block the temperature benchmark's 494 A_reported
  labels came from (verified: benchmark row `interaction_000026` ↔ properties of
  interaction 26, `optimal_temperature` 45.0).
- 361 free-text "optimal/optimum pH" mentions in `assay_notes`/methods (narrative;
  the structured field is the usable source).
- `additional_conditions` has pH-ish keys (`ph_levels`, `pH_values_tested`,
  `ph_range_tested`, …) but they hold **narrative ranges** ("4.0-10.0", "6 or 8") —
  no minable activity-vs-pH series. `observations.csv` has only 55 pH-unit rows of mixed
  reliability. → PlasticDB yields **explicit optima only, no sweep-derived pairs**.
- pH as assay *condition*: `experiments.ph` non-null on 42,996/61,612 rows.

**PAZY — pH is an assay condition** (`data.assay.conditions.ph`) on **7,247/7,740 (93.6%)**
assays. Explicit optimal-pH fields: exactly **1** structured hit across all payloads
(free-text `"reported_optimum_pH": "pH 6.0"`) — unverifiable, not usable. **PAZY pH
labels must be derived from activity-vs-pH sweeps.**

### 2.2 Label inventory by source (mirrors the temperature A/B/C structure)

| source | type | labels | papers | with sequence |
|---|---|---:|---:|---:|
| **PlasticDB `properties.optimal_ph`** (A-type, reported) | optima | **495** objects → ~494 rows after the export's variant/dedup rules (444 interactions) | **217** | **248/495 (50%)** via `protein_id`/`protein_variant_id` → `proteins.csv`/`protein_variants.csv` `sequence` (the same direct join the temperature benchmark uses; no name matching needed) |
| **PAZY derived** (C-type, v2-inverted: ≥3 distinct pH, unique max, deduped by protein+DOI+temperature+pH) | optima | **306** (153 interior / 153 boundary; 6 near-ties) | **22** (2 mega-papers = 90.5%) | 143/306 (47%) via exact name+DOI match, 0 ambiguous |
| **PAZY derived** (B-type pairs, primary readout, within-experiment) | pairs | **5,271** rows over 642 experiments | 28 | n/a (pairs carry experiment features) |

Source overlap: 77 papers hold pH data from both PlasticDB and PAZY; 140 are
PlasticDB-only, 97 PAZY-only. 41 PlasticDB pH rows sit on the two PAZY mega-papers.
Cross-source entity dedup at build time reuses the DOI+polymer review-group machinery.

### 2.3 PAZY pH experiments (v2 standard inverted)

| quantity | full PAZY | retained-only |
|---|---:|---:|
| experiments with ≥1 pH value | 3,407 | 864 |
| experiments with a single pH (→ **no label**, never interpreted as an optimum) | 2,330 | 812 |
| experiments with ≥2 distinct pH (→ pairs) | 642 | 52 |
| experiments with ≥3 distinct pH (sweeps → optima) | 561 | 12 |
| comparable pair rows, v2-style | **5,271** | 431 |
| candidate optima | **306** | 8 |

**82% of PAZY pH evidence sits in the archived overlap pool**; retained-only is not
viable. For pH, PAZY is a *sweep* source and PlasticDB has no pH sweeps, so re-including
archived assays duplicates no pH evidence — a deliberate, documented policy change with
an `in_temperature_overlap` flag per row.

### 2.4 Distributions

- **PlasticDB reported optima (495)**: median 8.0; mode 8.0 (132), 9.0 (120), 7.0 (64),
  6.0 (51), 7.5 (40), 8.5 (23); range 2.5–11.0. **100% within ±0.5 of the integer
  pH 3–11 grid.**
- **PAZY derived optima (306)**: mode 7.5 (80, mostly boundary), 9 (58), 5.5 (35);
  interior-only concentrated at 5.5–8.0.
- Combined, the two sources cover the grid far better than PAZY alone; macro groups must
  be recomputed on the combined label set at build time.
- Substrate semantics: 146/495 PlasticDB property objects name a substrate — PET (60),
  pNP-model esters (pNPB/pNPA, ~48), PURp1, PHB… **many explicit optima are characterized
  on model substrates, not plastics** — a real limitation; substrate/polymer must be
  recorded per row (resolution via interaction→plastics at build time, as the temperature
  export does).
- PAZY condition completeness (pH-bearing): temperature 97.7% · buffer 98.7% ·
  enzyme_preparation 100% · duration 94.2% · substrate_amount 37.7% (own experiment key;
  never wildcard-merged).

### 2.5 Sequences — binding constraint, now much softer

- PlasticDB A-type rows: sequences join **directly by id** (50%) — identical mechanism to
  the temperature benchmark's A_reported rows.
- PAZY rows: no sequences in payloads (documented in `scripts/merge_pazy.py`); exact
  normalized name+DOI match recovers 298/481 pH-bearing proteins (62%), 143/306 optima
  (47%), 0 ambiguous; spot-checked (UMG-SP-1, TfCut2). Everything else stays null.
- The pH benchmark is **sequence-optional by design**; features must not require sequences.

### 2.6 Duplicates and licensing

- PlasticDB A-type: dedup/variant handling inherited from `export_dataset.py` (the
  temperature export's exact rules; 494 A rows ↔ 524 temperature objects shows the
  expected attrition).
- Cross-source (PlasticDB vs PAZY): pH-label duplicates cannot be exact (different label
  semantics); shared-DOI/polymer groups get review flags like the temperature merge.
- Within PAZY: retained/archived are disjoint partitions; 9 exact duplicates removed at
  ingestion.
- Licensing: PlasticDB CC BY 4.0; **PAZY has no licence declaration** — the dataset card
  must state that PAZY-derived rows carry no OpenPlastic licence.

---

## Proposed dataset-construction rules (for validation — nothing built yet)

1. **Sources: PlasticDB `properties.optimal_ph`** (A-type reported optima, direct
   sequence join, export rules inherited from `export_dataset.py`) **+ full PAZY**
   (retained + archived overlaps) for sweeps with an `in_temperature_overlap` flag.
2. **Labels.** A-type: one optimum per interaction/protein/variant following the
   temperature export's dedup rules. B/C-type: v2 standard inverted — allowlisted
   higher-is-better readouts, qualifier inequalities excluded, ~ kept; primary readout =
   most pH points → replicates → metric priority; pairs for ≥2 distinct-pH means
   (`comparison_weight = 1/n_pairs`); optima for ≥3 with unique max; boundary included +
   flagged; near-ties flagged; single-pH assays never labeled.
3. **Prediction grid: pH 3–11, step 1.0 (9 candidates), tolerance ±0.5.** Covers 100% of
   PlasticDB reported optima and all PAZY derived optima (every observed optimum within
   0.5 of a grid point). Freeze after the builder reports the combined distribution.
4. **Macro groups**: recomputed on the **combined** label set (PlasticDB is alkaline-heavy,
   PAZY sweeps neutral-heavy); paper counts per group checked before freezing.
5. **Sequences**: direct id join for PlasticDB rows; exact name+DOI match (unique only)
   for PAZY rows; null elsewhere. No fuzzy matching. Sequence-optional features.
6. **Files**: `dataset/ph/<version>/{optimal_ph.jsonl, ph_pairs.jsonl, ph_assays.jsonl,
   feature_schema.json, dataset_card.md, manifest.json}` — separate namespace; temperature
   directories untouched; every row carries source provenance (PlasticDB ids / PAZY assay
   indices).
7. **Splits**: `splits/ph/<version>/` — deterministic paper-grouped folds; leakage checks
   across optima ↔ pairs ↔ assays (shared experiment ids) and across sources (shared
   DOI+polymer review groups).
8. **Reporting**: headline metrics on all optima; interior-only PAZY metrics alongside;
   per-fold numbers reported (paper concentration risk).

## Known limitations for `dataset_card.md`

- Paper concentration: PAZY optima 90.5% on 2 papers; PlasticDB side is broader (217
  papers) but its pH rows concentrate on temperature-benchmark papers (394/495).
- ~50% of PlasticDB pH optima and 47% of PAZY optima have sequences; PAZY licence
  undeclared; many PlasticDB optima measured on model substrates (pNP esters) rather
  than plastics; PAZY boundary maxima = 50% of derived optima.
