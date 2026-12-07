# Dataset v0.0.1 — PAZy expansion under a condition-aware v2 standard

**Trial-run designation (maintainer decision, 2026-12-01):** the expansion is
published as **v0.0.1** (0.x = not yet a stable release) rather than v1.1.0; it
extends the frozen v1.0.1-prepazy corpus and supersedes no published version.

Task: extend the benchmark with **all scientifically valid PAZY temperature-series
labels, including papers outside the v1.0.1 paper universe**, harmonize the optimum
definition across PlasticDB and PAZY, and rerun the three existing models. Nothing
is pushed or published without maintainer approval; protocol v1.0, the frozen
releases (v1.0, v1.0.1-prepazy, v1.0.1), their splits and their results are
untouched.

## Audit of the v1 (v1.0.1) PAZY extraction

Audited `dataset/v1.0.1/pazy_assays.jsonl` (1,489 records, 106 metric-type × unit
combinations, 320 numeric v1 series) against the v1 grouping
`(protein_id, doi, metric_type, unit)`:

- **Unrelated experiments merged.** 67 of 320 numeric v1 series mixed distinct
  condition fingerprints (e.g. protein 155 measured at pH 9 *and* pH 7.5; protein 16
  at 24 h *and* 72 h). 132 of 340 series mixed analytes/substrates (e.g. TOC from
  PHB *and* PLLA powder; MDA + AHA monomer + AHA dimer co-products).
- **Two of v1.0.1's four C_pazy_series optima were boundary artifacts.** paper_0405
  "peak 50 °C (boundary)" = two merged experiments (pH 6/114 h: interior peak 60 °C;
  pH 7/72 h); paper_0570 "peak 30 °C (boundary)" = merged readouts/conditions (v2
  interior peak 37 °C, values 40.5/45.0/10.2/8.5 at 30/37/45/55 °C).
- **Inequalities and unphysical values in scope.** 30 measurements carry `<`/`>`
  qualifiers (not rankable), 5 negative values; 712 measurements belong to
  direction-ambiguous `other` metrics (surface tension, Mn, ΔOD rates).
- Single assay temperatures were never promoted by v1 (correct), and 2 of its 4
  optima were interior (correct).

## The v2 standard (`scripts/extract_pazy_labels_v2.py`)

Two-level experiment/readout definition:

- **Experiment** = one temperature series keyed by (protein, DOI, pH, duration,
  enzyme preparation, substrate loading, substrate, material form/morphology/
  particle size/crystallinity/pretreatment, polymer subtype). Missing condition
  components form their own group (conservative: never wildcard-merged).
- **Readout** = (analyte, metric_type, unit) within an experiment; restricted to an
  explicit higher-is-better allowlist (specific/relative activity, product
  concentration/amount/release rate, conversion, mass loss, MW reduction,
  product-coupled fluorescence). `<`/`>` excluded, negatives excluded, `~` kept.
- **Labels** from the deterministically elected primary readout (most temperatures,
  then most replicates, then metric-class priority): all within-experiment pairs
  with `comparison_weight = 1/n_pairs`; an optimum needs ≥ 3 distinct temperatures
  and a unique replicate-averaged maximum; boundary maxima included and flagged;
  secondary readouts recorded with peak-agreement in provenance.
- **Paper universe from BOTH label files** — see the leakage catch below.

Verified on the two richest papers that near-duplicate optima are genuinely distinct
experiments, not curator duplicates: paper_0289 (PEF) contributes two 65 °C optima =
amorphous film (2 % crystallinity) vs powder (16 %), different pretreatments;
paper_pazy_002 (PBAT) contributes four 65 °C optima = {milled powder, washed film} ×
{24 h, 72 h}. `is_representative` is NOT a dedup flag (a filter would drop ~75 % of
records); detection/agitation fields vary within real sweeps and stay in provenance,
not in the experiment key.

## Leakage catch

DOI `10.3390/catal7110318` belongs to benchmark paper **paper_0364**, which is
pairs-only (its DOI never appears in optimal_temperature.jsonl). The v1-style
optimal-only paper map minted it as `paper_pazy_008`, splitting one paper across CV
folds. Fixed: the v2 extractor builds the DOI→paper map from optimal **and** pairs
rows. Result: 7 new papers (not 8), 5 benchmark papers touched, 16 labels re-attached
to paper_0364. Regression-guarded in `tests/test_v0_0_1.py`.

## Release

`scripts/build_v0_0_1.py`, from `dataset/v1.0.1-prepazy` (frozen) + v2 labels — **not**
from v1.0.1, because v2's benchmark-paper labels supersede v1's (layering would
double-count the experiments and preserve the two boundary artifacts):

- optimal 899 → **925** (+26 v2 series optima; peaks 30–80 °C, all interior,
  21 on new papers); pairs 12,418 → **12,803** (+385; 322 on new papers);
- 394 papers (+7: `paper_pazy_001..007`, paper_year null — documented limitation,
  not a model feature); splits regenerated deterministically
  (`make_splits.py --version v0.0.1`, base_seed 0, balanced 79/79/79/79/78);
- off-grid series temperatures kept verbatim (37/65/75/80 °C etc., as v1.0.1 did);
- metadata carries the extraction audit, the new-paper map and a sha256 file
  manifest; README documents limitations of inherited labels (no
  `tested_temperatures` on PlasticDB rows, PAZY licence undeclared, missing
  PAZY condition components keep experiments split).

Validation: `pytest tests/ -q` → **58 passed** (53 existing + 5 new release tests:
checksums, prepazy byte-identity, PAZY row properties, new-paper DOI disjointness,
supplement/union partition, 15-fold paper-disjointness).

## Model reruns (dataset v0.0.1)

| model | v1.0.1 official (CI) | v0.0.1 local (macOS) | v0.0.1 official (CI) |
|---|---:|---:|---:|
| openplastic_coverage_ensemble_v1_0_1 | 60.2127 | 60.06 | **59.876** (rank 1) |
| openplastic_reg_kernel | 58.2032 | 56.62 | **56.6218** |
| baseline_plastic_only | 41.6912 | 40.39 | **40.3894** |

All three `results/v0.0.1/models/*.json` pass `scripts/verify_results.py`; the
leaderboard ordering is unchanged (champion first). On the harder PAZY-expanded
trial set every model drops 0.3–1.6 points relative to v1.0.1, with the ranking
preserved.

**Official CI publication:** pushed as `ea3eb8c` (release) + `26560d1` (site,
rename, `[skip ci]`); three official `workflow_dispatch` evaluations ran on
`dataset_version v0.0.1` (runs #7, #9, #10, 2026-12-01T23:09–23:30Z; run #8 was
lost to a concurrency-group race and successfully re-dispatched). The trusted
`publish` job committed `results/v0.0.1/` (statistics, three model result files,
leaderboard) to `main`, and GitHub Pages serves the new default view. The
champion's result records `evaluator_commit 44868bf`, `dataset_sha256 832b8fff…`
and submission name "OpenPlastic-CoverageEnsemble".

**Display-name change (maintainer decision):** the champion's public model name
is shortened from "OpenPlastic-CoverageEnsemble-v1.0.1" to
**"OpenPlastic-CoverageEnsemble"** (matching the naming style of the other
entries). The submission id and directory (`openplastic_coverage_ensemble_v1_0_1`)
are unchanged, so historical result files keep their linkage; frozen v1.0.1
results still record the name under which they were evaluated. Champion breakdown by label
source (pooled 3-repeat predictions): A_reported top1 0.426 / MAE 9.5 (n=1482),
B_sweep top1 0.523 / MAE 7.3 (n=1215), **C_pazy_series top1 0.256 / MAE 15.4
(n=78 = 26 optima x 3 repeats)** — the new PAZY series labels are the hardest
subset (no sequences, hence no ESM features; off-grid peaks 37/65/75/80 °C; new
papers), which quantifies the remaining headroom rather than inflating scores.

Known local↔CI offset: identical code scores ~+0.3–1.3 higher locally than on CI
Linux; only CI numbers are official. Publish flow after approval: push →
`evaluate.yml` runs the 3×5 protocol on CI → `publish` job re-verifies and rebuilds
statistics/leaderboard. Nothing has been committed or pushed from this work.
