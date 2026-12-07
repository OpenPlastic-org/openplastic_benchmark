# Phase 2 — pH dataset construction (built: `dataset/ph/v0.1.0`, trial)

Build tools: `scripts/extract_pazy_ph_labels.py` (PAZY sweeps, v2 standard with pH swept)
→ `scripts/build_ph_dataset.py` (assembly) → `scripts/make_ph_splits.py` (folds).
Tests: `tests/test_ph_dataset.py` (15 tests, part of the CI suite).

## Shipped files (`dataset/ph/v0.1.0/`)

| file | rows | content |
|---|---:|---|
| `optimal_ph.jsonl` | **834** | 469 `A_reported` (PlasticDB `properties.optimal_ph`) + 365 `C_pazy_series` (PAZY sweeps, v2-inverted) |
| `ph_pairs.jsonl` | **3,491** | within-experiment pH preferences, `comparison_weight = 1/n_pairs`, alternated `preferred` |
| `ph_assays.jsonl` | **7,740** | ALL PAZY assays (retained 1,489 + archived-overlap 6,251), envelope preserved, `in_temperature_overlap` flag |
| `feature_schema.json` | 29 features | temperature schema minus `ph` (the target) plus `assay_temperature_c` and `buffer` |
| `dataset_card.md` | — | provenance, licensing, limitations, regeneration |
| `metadata.json` | — | counts + sha256 manifest (manifest verified by tests) |
| `splits/ph/v0.1.0/cross_paper.json` | 228 papers | 3 repeats × 5 folds, 45–46 test papers/fold, paper-disjoint |

## Key numbers

- **834 optima over 228 papers** (24 papers carry both optimum and pair labels; union
  split over both files). 627/834 (**75 %**) carry a sequence.
- **Grid coverage 100 %**: every `best_ph` lies within ±0.5 of the candidate grid
  pH 3–11 step 1 (labels span 2.5–11.0).
- best_ph histogram (0.5 bins): mode 9.0 (200), 8.0 (166), 7.5 (136), 7.0 (94), 6.0 (80),
  5.5 (37), 6.5 (39), 8.5 (42); sparse below 5 and above 9.5.
- Candidate macro groups (all with real paper support now):
  acidic ≤ 6.0 → n=128 / 23 papers · neutral 6.5–7.5 → n=265 / 65 · alkaline ≥ 8.0 →
  n=433 / 165.
- PAZY side: 365 optima (172 interior / 168 boundary_high / 25 boundary_low, 8 near-tie),
  3,491 pairs from 438 labeled experiments; 14 exact-tie maxima skipped;
  **97 % of PAZY optima come from the archived overlap pool** (flagged per row) —
  without it: 8 optima, 431 pairs.
- A-side attrition mirrors the temperature precedent: 495 objects → 469 rows (experiments
  whose interaction is missing drop out; temperature had 524 → 494).
- Cross-source duplicates: **9 same-enzyme A/C pairs, all concordant (within 1.0 pH)**;
  flagged `cross_source_optimum` in provenance on the C row.
- Sequences: A rows join `proteins.csv`/`protein_variants.csv` by id (temperature's own
  mechanism); PAZY rows only via exact normalized name+DOI match (unique result only,
  0 ambiguous), flagged `sequence_source`. No fuzzy matching anywhere.

## Label derivation rules as implemented

1. Single-pH assays never produce labels (2,330 PAZY experiments excluded by design).
2. Experiments: protein + DOI + temperature + duration + preparation + substrate loading
   + substrate + material (form/morphology/particle size/crystallinity/pretreatment) +
   polymer subtype held fixed; pH swept; missing components form their own group.
3. Readouts: higher-is-better allowlist only; `<`/`>` excluded; `~` kept; negatives
   excluded; replicate means; primary readout = most pH points → most replicates →
   metric priority → name (deterministic).
4. Pairs from ≥ 2 distinct-pH means; optima from ≥ 3 with a unique max; boundary
   included + flagged; near-ties flagged; exact ties yield no optimum.
5. `tested_ph_values` deliberately null on A rows (brackets the answer — the temperature
   benchmark's own `tested_temperatures` argument); C rows carry the swept pH list
   (it IS the experiment definition, as `experiment_temperatures` is in provenance).

## Feature policy

- `ph` excluded (predicted variable); `assay_temperature_c` included (pre-experiment
  known — the dual of the temperature benchmark's `ph` feature).
- Tm: measured values + the temperature release's sequence-based estimates joined by
  enzyme_id; no new imputation fitted (documented in schema).
- ESM components: joined from `features/enzyme_embeddings.parquet` by enzyme_id (same
  values as temperature records); null for PAZY rows (no enzyme_id).
- PAZY rows carry the conditions they actually have (preparation, temperature, duration,
  buffer, material form/crystallinity, polymer); everything else null, never zero.

## Validation (tests/test_ph_dataset.py, all passing)

manifest checksums · label range/grid/ids · unique ids · C-row sweep flags · A-row
null-tested-pH · pair validity · schema covers every row and excludes `ph` · sequence
policy flags · assay pool flags · split covers all papers · folds paper-disjoint ·
no experiment spanning conflicting papers · every pair pH inside its experiment's sweep.

Full suite: **73 passed** (58 pre-existing + 15 new).
