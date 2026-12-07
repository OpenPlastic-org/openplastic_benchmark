# Phase 12 — Combined complete-source dataset + half-step prediction grid

**Status: ADOPTED.** Approved as protocol **`ph_v0.4`** over dataset **`ph v0.2.0`**;
the three official baselines were re-evaluated with the complete official 3×5 into
`results/ph/v0.3.0/` (ph_v0.3 results in `results/ph/v0.2.0/` and ph_v0.2 results in
`results/ph/v0.1.0/` stay frozen). The score blend, weights, σ, tolerances and
macro-group bounds are unchanged from ph_v0.3.

**The brief.** (1) Combine the complete original PlasticDB + complete PAZY data,
standardize, dedup, preserve provenance, and report each database's actual
contribution; extract valid optimal-pH labels and comparable pH pairs from both;
investigate degradation-activity records for auxiliary learning — without treating
ordinary experimental pH values as optima. (2) Retrain all three existing
architectures on the combined eligible data with continuous training labels and a
**0.5 pH prediction grid** — no new models, no hyperparameter searches. (3) Same
paper-grouped splits for all models, same tolerances/scoring/metrics, cross-database
leakage prevented, held-out papers excluded from all training and auxiliary data,
existing test papers preserved — a separately versioned benchmark for any new test
records. (4) Full official evaluation and a per-model comparison against ph_v0.3.

**How the evidence was produced.** New extractors
(`scripts/extract_plasticdb_ph_series.py`, extended
`scripts/extract_pazy_ph_labels.py --all-readouts --activity-out`) feed a versioned
rebuild (`scripts/build_ph_dataset.py --version v0.2.0`) and an anchored split build
(`scripts/make_ph_splits.py --anchor-from v0.1.0`). The three shipped submissions kept
their architectures and hyperparameters; only the prediction-grid decoders were
updated. All scores below come from the official evaluator, 3 repeats × 5 folds per
model, verified by `scripts/verify_ph_results.py`.

---

## 1. What "complete" means, and what each database actually contributes

**PlasticDB** (release 2026.48, CC BY 4.0, sibling repo `openplastic/dataset/`):
the complete public records. Both of its pH label types are now extracted.

- *Reported optima* (`A_reported`): already fully extracted in v0.1.0 — 495 numeric
  `optimal_ph` objects → 3 lost to null `interaction_id` → 23 `(interaction, best_ph)`
  duplicates → **469 rows**. Nothing recoverable remains; the earlier
  `properties.specific_activity` reconstruction (12 groups / 3 papers, already in the
  dataset) is superseded by the observations-based series below.
- *Condition-matched pH series* (new, `B_plasticdb_series`): reconstructed from
  `observations.csv` under the temperature pipeline's own machinery (§2). Extraction
  yields **1,149 optima + 17,022 comparisons from 2,504 settings**, over 78 papers
  (41 of them PlasticDB-series-only). Plus **40,651 auxiliary activity records**
  over 954 papers.

**PAZY** (schema 4.2, licence undeclared): the pinned 7,740-assay export *is* the
complete supply — nothing beyond it exists in the repo or upstream. v0.2.0 extracts
everything it can support: **365 optima** (primary readout, unchanged from v0.1.0 to
the record), **4,421 comparisons** (3,491 primary + 930 secondary readouts — up from
3,491), and **7,328 auxiliary activity records** over 2,911 experiments / 161 papers.

**Per-database contribution to the shipped v0.2.0 dataset:**

| contribution | PlasticDB | PAZY | total |
|---|---:|---:|---:|
| optimal-pH labels | 1,618 (469 A + 1,149 B) | 365 (C) | **1,983** |
| pH comparisons (pairs) | 17,022 (B) | 4,421 (C) | **21,443** |
| auxiliary activity records | 40,651 | 7,328 | **47,979** |
| papers with optima | 243 (216 A-side ∪ 78 B-side) | 22 | 265 |
| papers, union with pairs | 296 | 106 | **301** (was 228) |

Dataset totals: 1,983 optima over 301 papers (v0.1.0: 834 / 228), 21,443 pairs
(v0.1.0: 3,491), 7,740 assay provenance rows, 47,979 auxiliary activity records.
1,748 of 1,983 optima carry a sequence; every optimum lies within 0.5 of the new grid.

**Concentration warning (kept from the card, now bigger).** The B source is dominated
by one systematic screening study: paper_1551 (10.1038/s41467-026-78471-3,
computational PET-hydrolase design, 519 variants assayed at pH 5.5–8.5) contributes
717 of the 1,149 B optima (62%) and 9,230 of the 17,022 B pairs (54%). Overall the
largest paper holds 36% of all optima. The paper-macro metric (30% of the score)
weights papers equally precisely because of this; the micro metrics see the skew.

## 2. How the PlasticDB series were reconstructed (B_plasticdb_series)

A mirror of the temperature benchmark's comparable-observation pipeline
(`openplastic/prediction/build_dataset.py`) with pH as the swept variable:

- the same 13-type higher-is-better readout allowlist (monomer_released,
  weight_loss, activity_detected, …); qualifier inequalities excluded, approximate
  values kept, negative values excluded as unphysical;
- the same comparable group (paper | measurement_type | unit | effective time) and
  the same setting key (group × interaction × assay temperature × substrate form ×
  method category) — unrelated experiments are never merged; assay pH is the swept
  dimension and temperature/duration stay conditioning features (experiments with
  null temperature are kept: temperature is a condition here, not the label);
- **deliberate deviations from temperature precedent**, each documented in the card:
  per-(setting, pH) cells are replicate-averaged **means**, not maxima (the max of n
  replicates grows with n and would bias toward the pH value that happens to have
  more replicates); **boundary maxima are included** and flagged `optimum_type`
  (matching the C_pazy_series standard; temperature kept interior peaks only);
  near-ties (runner-up within 1% relative) are flagged `near_tie` (30/1,149);
  optima are deduplicated on `(interaction_id, best_ph)` (temperature's
  `build_labels` rule; 63 dups dropped). Series size is mostly 4 points at 1.0 pH
  spacing; boundary split: 585 boundary_high / 526 interior / 38 boundary_low.

**PAZY extension.** `--all-readouts` exports comparisons from *every* eligible
readout of an experiment (`provenance.readout_rank`, rank 1 = the elected primary),
with `comparison_weight = 1/n_pairs_of_experiment` so one experiment still carries
exactly one vote total. Default mode reproduces the frozen v0.1.0 labels exactly
(verified: 365 optima and 3,491 primary pairs identical).

**Activity records (auxiliary).** `ph_activity.jsonl` ships every structurally valid
numeric activity measurement at a known assay pH from both databases, replicate-
averaged, with `direction_class` (`higher_is_better` for allowlisted readouts, 91.3%
of records; `direction_unestablished` for 2,056). Ordinary single-pH experimental
values are **never** interpreted as optima. Decision: the file is shipped as
auxiliary material and provenance but **not wired into model training** in v0.2.0 —
usable-direction activity is already captured in the pairwise file, direction-
unestablished readouts would need per-readout sign conventions, and admitting
raw activity as training signal requires an evaluator API change (new protocol
version). All 47,979 records are excluded from splits, training and scoring in this
evaluation.

## 3. Leakage controls

- **Paper-level identity across databases**: PAZY-only DOIs are re-mapped onto their
  PlasticDB paper identities where one exists (same remapping as v0.1.0), so one DOI
  never contributes labels under two identities; the splits remain paper-grouped.
- **Record-level duplication flagging**: 63 B optima re-derive a pH the same
  interaction reports as an A optimum; both rows are kept with different label
  semantics, flagged `provenance.cross_source_optimum` (mirrors the temperature
  benchmark, which also keeps A- and B-type rows side by side).
- **Splits read only `optimal_ph.jsonl` + `ph_pairs.jsonl`**; the auxiliary activity
  file never enters a fold. Models receive only the fold's training rows — held-out
  papers are excluded from labels, pairs, priors, calibration and blend-weight
  selection by construction (same evaluator contract as ph_v0.3).
- **Anchored splits** (`splits/ph/v0.2.0/cross_paper.json`, §4): verified
  684/684 existing test-paper assignments preserved; a paper that was test in v0.1.0
  is test in v0.2.0, so no record a published score was earned on can leak into
  training here.

## 4. Anchored splits (why and how)

The v0.1.0 split builder permutes the full sorted paper list per repeat, so 73 new
papers would reshuffle *every* fold assignment and destroy test-set comparability.
`scripts/make_ph_splits.py --anchor-from v0.1.0` instead: keeps every existing paper's
`(repeat, fold)` slot verbatim; sorts the new papers, permutes them with the repeat's
seed, and greedily assigns each to the currently smallest fold (ties to the lowest
index). Result: 684/684 anchor assignments preserved, 73 new papers balanced to
test sizes 60/60/60/60/61 in all three repeats. The 73 added papers are all
PlasticDB-series (823 B optima + 11,644 B pairs land on them; no paper was dropped).

## 5. Prediction grid: 1.0 → 0.5 pH (the protocol change)

Measured on the shipped v0.2.0 labels: **60.5% of optima are exact half-steps**
(1200/1983) and 98.4% lie exactly on a 3.0–11.0 × 0.5 grid; mean distance from an
optimum to the nearest grid point drops 0.307 → 0.004. The integer grid forced
models to spend their whole ±0.5 tolerance to hit those labels — a labelling
artefact, not a modelling difficulty. The adjacency discipline is unchanged: three
adjacent recommendations are still one answer dressed as three, tolerances stay
**absolute** (0.5 / 1.0) so published boards remain comparable, macro-group bounds
are untouched, and σ = 0.5 is now exactly one prediction-grid step. Rejected: a
0.25 grid (33 points, tolerance/adjacency pathologies), and shrinking the tolerance
to 0.25 to "compensate" (would break comparability with the frozen boards).

Model decoders updated accordingly (architecture/hyperparameters untouched):
hardcoded grids → 17 points in all three submissions; the reg-kernel residual
snapping `round(y / 1.0)` → grid-step snapping derived from `GRID` in both
LightGBM-based models; `KERNEL_BW = 0.5` (= tolerance = one grid step, as in the
temperature port) unchanged.

## 6. Official results: ph_v0.3 vs ph_v0.4

Full 3×5 (3 repeats × 5 paper-held-out folds) per model, `results/ph/v0.3.0/`.
**Scores are not cell-for-cell comparable** — dataset, paper pool, anchored (but
extended) test sets and prediction grid all changed; MAE is quoted because it is
grid-free, and even it moves with the test set.

| model | Score ph_v0.3 | Score ph_v0.4 | MAE (pH) old → new | RMSE old → new | pairwise exp-bal. old → new | paper-macro soft old → new |
|---|---:|---:|---|---|---|---|
| pH-PairsEnsemble | 49.18 | **50.81** | 0.977 → **0.829** | 1.275 → 1.153 | 0.557 → 0.688 | 0.462 → 0.406 |
| pH-RegKernel | 47.81 | **50.31** | 1.001 → 0.888 | 1.298 → 1.164 | 0.546 → 0.683 | 0.456 → 0.434 |
| pH-Baseline-Prior | **49.27** | 47.97 | 0.986 → 0.883 | 1.340 → 1.201 | 0.542 → 0.624 | 0.469 → 0.325 |

Also per model (ph_v0.4, pooled): micro soft prior/kernel/ensemble 0.433/0.421/0.460;
soft top-3 0.733/0.682/0.667; pairwise resolvable share 46/60/56%; activity retention
0.551/0.591/0.601 (n=365 measured curves); n=1,983 test records per repeat.
Lift over the prior reference: ensemble +2.84 (5.5% of headroom), kernel +2.34 (4.5%).

**Reading.**

- **The ranking inverted.** On ph_v0.3 the polymer-only prior led (49.27 > 49.18 >
  47.81); on ph_v0.4 it is last by a clear margin (−2.84 vs the ensemble). Two
  drivers: the combined data more than doubles the pairs the pair-trained utility
  learns from (3,491 → 21,443, from 2 databases), and the new B papers are exactly
  where a polymer lookup fails — the prior's paper-macro soft collapses
  (0.469 → 0.325) while the feature-based models hold (0.456 → 0.434).
- **Absolute difficulty is down**: every model's MAE improved (0.83–0.89 vs
  0.98–1.00) and micro soft rose for all three, mostly because 98.4% of labels now
  sit exactly on the prediction grid instead of half a tolerance away from it.
- **Per-repeat stability is good**: e.g. ensemble micro soft 0.456/0.462/0.462,
  pairwise 0.684/0.694/0.685; the board order is identical in every repeat.
- **Tails are still the headroom**: pooled top-1 in the acidic group is 0.13–0.18
  (ensemble 0.00 — it never names an acidic value first) and 0.08–0.23 in the
  alkaline group, versus 0.69–0.76 mildly alkaline. The macro half of the score
  remains unsolved.
- **Runtime/memory stay trivial**: slowest model 4.0 s train / 0.6 s predict per
  fold, peak 743 MB (limits: 30 min / 8 GB per fold).

## 7. Files (all new, nothing frozen touched)

```
dataset/ph/v0.2.0/            new dataset (card, metadata, feature_schema, 4 jsonl)
splits/ph/v0.2.0/             anchored cross_paper.json (v0.1.0-anchored)
results/ph/v0.3.0/            official 3x5 results, leaderboard, statistics
scripts/extract_plasticdb_ph_series.py       new: B-series + PlasticDB activity
scripts/extract_pazy_ph_labels.py            extended: --all-readouts, --activity-out
scripts/build_ph_dataset.py                  versioned assembler (A+B+C, activity)
scripts/make_ph_splits.py                    --anchor-from support
src/models/ph_{baseline_prior,reg_kernel,pairs_ensemble}/   0.5-grid decoders
configs/ph_config.yaml                   ph_v0.4 / v0.2.0 / v0.3.0 + 17-point grid
```

## 8. Decision record

- B cell aggregation = replicate mean, not max (replicate-count bias); boundary
  optima kept + flagged (C-series standard); dedup on (interaction, best_ph);
  pairs not deduped across settings (within-setting evidence).
- PAZY "complete" = the pinned 7,740-assay export (nothing more exists anywhere);
  secondary readouts contribute pairs, never optima.
- Activity file shipped, not trained on (direction ambiguity; evaluator API change
  would be required) — a future protocol may admit it as auxiliary signal.
- Anchored splits over re-splitting (test-set continuity is the point of the freeze
  rule); greedy smallest-fold assignment for new papers, seeded and sorted for
  determinism.
- 0.5 grid adopted with absolute tolerances untouched; σ unchanged (now = 1 step);
  no hyperparameter changes anywhere.
