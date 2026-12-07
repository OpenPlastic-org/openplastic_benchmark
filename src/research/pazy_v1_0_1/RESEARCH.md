# PAZy v1.0.1 research log

Working notes for the campaign that started from Codex's
`src/models/openplastic_coverage_ensemble` (official score **59.51**, evaluated
2026-11-30 21:56, `results/v1.0.1/models/openplastic_coverage_ensemble.json`).
Research target: OpenPlastic Score >= 70. Protocol v1.0, dataset v1.0.1 — both frozen.

## Where the score is lost (from the published evaluation only)

- micro top-1 0.462 vs top-3 0.841: the densities are too flat; 0.42 of the top-3 mass
  in the `moderate` group (40% of rows) is spent on candidates that top-1 could claim.
- macro tails: `low` top-1 0.333 (n=372), `very_high` 0.317 (n=189).
- worst polymers (n>=30): PLA 0.167, Nylon 6 0.282, PBS 0.300, Impranil 0.333.
- 62% of test labels sit exactly on grid points, 27% on 5 deg boundaries (covered by two
  grid candidates), only 3 of 2697 labels are unreachable by any grid triple.

## Leakage rules adopted

- Model families are compared with paper-grouped inner CV **inside each outer fold's
  training partition only** (`src/research/experiments/common.py`); outer test labels are
  never read. The inner utility is the official score semantics (asserted equal by
  `tests/test_coverage_model.py`).
- PAZy supplementary assays are usable **only when their DOI belongs to a paper present
  in the training data of the current fold** (`_pazy_ctx`). A model cannot know which
  papers are held out, so anything else risks reading test-fold evidence. PAZy records
  carry no enzyme sequences, so there is no enzyme-level join — only paper/DOI level.

## Families under comparison (src/research/experiments/variants.py)

| kind | family |
|---|---|
| boost7/15/24, extra2/5, forest, reg_mae, reg_rmse | score-aware tree ensembles on outcome masks (dense re-implementation of the submission's kinds) |
| ordinal, ordinal_deep, ordinal_nopair | survival/ordinal response curve with pairwise midpoint supervision (ablates the 12,418 comparisons) |
| cover | candidate-cover classifier, one row per (record, grid candidate) |
| bt_curve | pure pairwise tournament: P(prefer a over b) from comparisons only, curve via round-robin |
| knn_dist | sequence-similarity kNN in ESM-2 component space |
| knn_boost | tree classifier + kNN-ESM and target-encoding features |
| pazy_prior | PAZy family-level activity-weighted temperature curve (training-DOI only) |
| pazy_feat | tree classifier + PAZy curve features (training-DOI only) |

Run:

```sh
DYLD_LIBRARY_PATH=$HOME/Library/Python/3.9/lib/python/site-packages/sklearn/.dylibs \
  .venv/bin/python src/research/experiments/run.py --kinds all --workers 3
```

(The `DYLD_LIBRARY_PATH` export is a local-macOS necessity: LightGBM's bundled dylib
finds `libomp.dylib` inside scikit-learn's `.dylibs`. CI on Linux needs none of this.)

## Results

### Round 1 — single kinds, 15 outer folds x paper-grouped inner CV (`results_round1.json`)

| kind | inner score | micro top1/top3 | macro top1/top3 | MAE | s/fold |
|---|---|---|---|---|---|
| ordinal_deep | 57.72 ± 1.78 | .444/.813 | .420/.754 | 9.04 | 8.7 |
| ordinal | 57.65 ± 1.76 | .438/.809 | .432/.752 | 9.17 | 8.7 |
| ordinal_nopair | 57.61 ± 2.30 | .448/.818 | .404/.751 | 8.87 | 3.0 |
| reg_mae | 56.61 ± 1.38 | .441/.822 | .376/.750 | 8.83 | 1.0 |
| reg_rmse | 56.42 ± 1.57 | .430/.825 | .376/.757 | 8.94 | 0.9 |
| cover | 55.52 ± 3.02 | .435/.794 | .388/.746 | 9.28 | 1.8 |
| forest | 55.32 ± 2.42 | .424/.786 | .381/.734 | 9.59 | 12.0 |
| boost7/15/24 | 54.1–54.3 | .41/.78 | .37/.73 | 9.9 | 5–7 |
| pazy_feat | 54.12 ± 2.54 | = boost15 (features near-constant) | | | |
| extra5 / extra2 | 54.0 / 53.7 | | | 10.1 | |
| knn_boost | 53.42 ± 1.93 | | | 10.06 | |
| pairs_aug | 53.62 (3-fold check) | = boost15 | | | |
| knn_dist | 49.62 ± 2.33 | | | 11.69 | |
| pazy_prior | 28.59 ± 3.01 | | | 19.55 | |
| bt_curve | 24.62 ± 0.96 | | | 28.90 | |

**Findings.** (1) Pairwise comparisons add nothing in any form tested: `ordinal` with
pair-midpoint supervision ≈ `ordinal_nopair` (57.65 vs 57.61), win-count pseudo-labels
= baseline classifier, and a dedicated tournament fails (24.6). (2) PAZy auxiliary
learning is leakage-safe only at DOI level (41/387 papers overlap); family curves are
too coarse (28.6) and curve features are near-constant (54.1 = boost15). (3) ESM-space
kNN adds nothing over boosted trees on the 21 supplied components (53.4 < 54.3).
(4) Dense one-hot encoding + missing indicators helps the ordinal/regression kinds most.

### Mixture simulation (v2 machinery, 13 candidates, greedy forward selection)

`mixture_sim.py` replicates the submission's full inner-CV + forward-selection loop
inside the leakage-free harness: **mean inner mixture score 59.64 ± 1.65**
(v1 reference: inner log 56.7–62.2, official 59.51). Selection lands on
ordinal/ordinal_deep in most folds with cover/forest/regression as fillers;
pairs_aug earns weight in 2 of 15 folds. The enriched pool is at parity with v1 —
the official 15-fold run decides.

### v2 submission & predict-time bug

`src/models/openplastic_coverage_ensemble_v2/` ships the shared-dense-matrix kinds,
the extended candidate pool and the per-record feature cache. First validation run
caught a real bug: a single-row predict frame types an all-missing categorical column
as float, which the fitted OneHotEncoder rejects (`ufunc 'isnan' not supported`).
Fixed by having `Encoder` remember fitted column types and coerce at transform
(`_prepare`); same hardening applied to the harness. Validator PASSED; 45 tests green.

### Official evaluation (v2, 2026-12-01)

`results/v1.0.1/models/openplastic_coverage_ensemble_v2.json` (uncommitted artifact;
`scripts/verify_results.py` passes 4/4):

- **OpenPlastic Score 60.29** — micro top-1/2/3 0.466/0.709/0.837,
  macro top-1/2/3 0.436/0.650/0.789, top-1 MAE 8.38 degC,
  train/predict 33.9 s / 8.3 s per fold, 837 MB peak.
- vs v1 (59.51): +0.4 pp micro top-1, **+2.5 pp macro top-1** — the entire gain is in
  the tail groups the diagnostics flagged: `low` top-1 0.333 -> 0.395,
  `very_high` 0.317 -> 0.376. Micro top-3 dips 0.4 pp (denser top-1 concentration).
- vs published champion `openplastic_reg_kernel` (58.04): +2.25.
- Rank on the local leaderboard: 1st. Research target 70 not reached; the leakage-free
  comparison shows the remaining gap is not closable with the tested families — the
  tails need evidence the current features do not carry.

See the final report for official numbers.

## Round 2 (2026-12-01): knowledge features, tail weighting, policy optimization

All numbers are paper-grouped inner scores on 15 outer folds via
`src/research/experiments/{variants,mixture_sim}.py`; outer test labels untouched.

### Knowledge-informed features (external biology, no labels)

Curated thermophile/hyperthermophile/psychrophile genus sets, thermophile phyla,
thermophile/cold species epithets, plus sequence compositional proxies (aliphatic
index, Pro/Gly/Cys/aromatic/(I+V)/(E+K)/(N+Q)). Coverage: 114/899 optimal rows get a
nonzero thermal class (benchmark's own `thermo_lineage` already flags 108 of them).

- `know_boost` 53.3, `know_reg` 56.4 (3-fold smoke): identical to base kinds — the
  boosted trees already extract everything these features encode.
- `know_ord` 56.45 = plain ordinal exactly (same folds).
- **`know_ord_tail` 58.41 ± 1.94 — best single kind ever** (plain ordinal 57.65):
  the stronger tail up-weighting (.3 + .7·len/(4·n_g)) is the active ingredient,
  macro top-1 0.434 → 0.444. Knowledge columns ride along.

### Other diversity candidates (all below their bases)

quantile-regression distributions 54.0; seed bagging 53.7; DART 54.1; colsample .5
~parity; polymer-family win priors (β .15) from the 12,418 comparisons neutral
(−0.4 to 0) — pairwise avenue now conclusively closed at four different designs.
Fixed sharpening α 1.5/2 neutral-to-harmful.

### Policy optimization (mixture_sim v3, 12-candidate pool)

Per fold: inner OOF greedy → coordinate ascent on continuous weights → per-group
overrides → sharpening α, all chosen on inner data only.

| stage | inner score (15-fold mean) |
|---|---|
| greedy (v2-style) | 59.94 |
| + continuous weight ascent | **60.43** |
| + group overrides, TRUE group routing | 64.06 (unattainable — needs labels) |
| + group overrides, PREDICTED group routing | 58.17 (router noise: −2.3) |
| + sharpening α selection | 58.36 |

Decision: ship = v2 machinery + `know_ord_tail` + `quant` in pool + greedy + weight
ascent; no group overrides, no sharpening. Sim-to-official transfer for v2 was
59.64 → 60.29, so the honest official expectation is ~60.5–61.5.

### Official evaluation (2026-11-30)

Shipped as `src/models/openplastic_coverage_ensemble_v1_0_1/` (display name
OpenPlastic-CoverageEnsemble-v1.0.1; developed and internally labelled "v3" —
renamed before publication so the submission identity carries the dataset version,
not an internal iteration counter). Result artifact:
`results/v1.0.1/models/openplastic_coverage_ensemble_v1_0_1.json` (uncommitted;
`scripts/verify_results.py` 5/5 ok; 15/15 evaluations completed, seed 1729):

- **OpenPlastic Score 61.55** — micro top-1/2/3 0.470/0.715/0.849,
  macro top-1/2/3 0.460/0.664/0.814, top-1 MAE 8.37 degC,
  train/predict 42.6 s / 12.3 s per fold.
- vs v2 (60.29): +1.26. vs v1 (59.51): +2.04. vs published champion
  `openplastic_reg_kernel` (58.04): +3.51.
- Group movement confirms the mechanism: `very_high` top-1 0.376 → 0.460 (+8.4 pp,
  the tail-weighted ordinal kind doing exactly what it was selected to do),
  `low` 0.395 → 0.419, `high` 0.477 → 0.499; the cost is `moderate` top-1
  0.496 → 0.462 (top-3 unchanged at 0.911). Macro top-3 +2.4 pp, micro top-3 +1.2 pp.
- Inner sim 60.39 → official 61.55: the policy layer transfers positively
  (v2 transferred 59.64 → 60.29).
- Research target 70 still not reached: ~8.5 points remain. Round 2 exhausted the
  identified honest levers (knowledge features, tail weighting, policy optimization,
  sharpening, quantile/bagging/DART diversity, family priors); the residual gap needs
  signal the current feature set does not carry (per-polymer family transfer,
  LDPE 0.06 / Nylon oligomer 0.13 top-1 remain the worst cells).
