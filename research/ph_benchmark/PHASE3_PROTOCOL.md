# Phase 3 — Optimal-pH evaluation protocol (`ph_v0.2`, trial)

Normative spec for the pH task. Bindings live in `benchmark/ph_config.yaml` +
`benchmark/ph_task.py`; tests in `tests/test_ph_protocol.py` (28, all passing).
The temperature protocol (`benchmark/config.yaml`, protocol v1.0) is untouched.

## 1. Task

Given pre-experiment features for one enzyme/organism–polymer pairing, return the **3
most promising pH values** for the degradation assay, best first, from the grid
**pH 3–11 in integer steps**. Values must be distinct, on-grid, finite (validated per
prediction, `validate_ph_prediction`).

Interface (identical shape to the temperature task):
`train(optimal_data, pairwise_data)` → model; `predict(model, sample)` → 3 pH values.
Optional: `score_ph(model, sample, ph)` for the pairwise diagnostic, mirroring
`score_temperature`.

## 2. Grid and tolerance

| parameter | value | rationale |
|---|---|---|
| `ph_grid` | 3…11 step 1 | covers 100 % of the 834 shipped optima at ±0.5; integer spacing avoids three adjacent recommendations that are one answer dressed as three (temperature's 10 C argument, pH-scaled) |
| `tolerance_ph` | 0.5 | half the grid step: the right candidate was named |
| `secondary_tolerance_ph` | 1.0 | one full step; reported as `acc_within_1ph_top1/top3` (temperature's `acc_within_10c_*`, named truthfully for pH) |
| labels outside grid | none | 5 optima at pH 2.5–3.0 sit within tolerance of grid point 3; nothing is clipped or dropped |

## 3. Macro groups (frozen for ph_v0.1)

Bounds `(min, max]`, matching `metrics.group_of`:

| group | range | records | papers |
|---|---|---:|---:|
| `acidic` | ≤ 6.5 | 167 | 32 |
| `near_neutral` | 6.5–7.5 | 227 | 60 |
| `mildly_alkaline` | 7.5–8.5 | 211 | 109 |
| `alkaline` | > 8.5 | 229 | 76 |

Policy inherited from the temperature protocol: every group ≥ 60 records from ≥ 30
independent papers. Rejected alternatives (all computed on the shipped v0.1.0 set):
the biochemically tidier `≤6.0 / 6.5–7.5 / ≥8.0` split fails the policy (acidic: 23
papers); `≤6.5 / 7.0–8.0 / ≥8.5` (3 groups) and `≤6.5 / 7.0–8.5 / ≥9.0` also satisfy
the policy but drop to 3 groups, changing the score's macro structure for no gain;
the 4-group `≤6.0 / 6.5–7.0 / 7.5–8.0 / ≥8.5` fails on the first group (23 papers).

## 4. Score and metrics

**OpenPlastic Score**, pH-specific weights since ph_v0.2 (see the changelog below for
why they diverge from the temperature task's 0.30/0.15/0.15/0.20/0.10/0.10):

```
0.35·micro_top1 + 0.15·micro_top2 + 0.05·micro_top3
+ 0.25·macro_top1 + 0.15·macro_top2 + 0.05·macro_top3        (× 100)
```

60% of the score rides on the first recommendation and 90% on the first two; the third
pick carries 10% (temperature: 50% / 75% / 25%). Micro/macro balance is 55/45.

All metric math is the shared `benchmark/metrics.py`, unchanged: micro/macro top-1/2/3,
top-1 MAE and RMSE, macro top-1 MAE, top-2/3 min-MAE, secondary-tolerance accuracies,
per-polymer / per-label-source / per-group breakdowns. Macro accuracy weights groups
equally and skips groups absent from a pooled test set (unchanged semantics).
`pairwise_accuracy` via the optional `score_ph` is a **diagnostic**, never part of the
score (temperature precedent: pairs are preferences, not optima).

**Reporting policy (approved rule 8):** official metrics pool ALL optima; the evaluator
additionally reports the `interior-only` breakdown (C rows with
`optimum_type = interior`) plus `by_optimum_type` and `by_label_source` breakdowns, so
boundary-max artefacts are visible without changing the ranked score.

## 5. Data and splits

- Dataset `dataset/ph/v0.1.0` (Phase 2): 834 optima (469 `A_reported` PlasticDB +
  365 `C_pazy_series` PAZY sweeps), 3,491 within-experiment pairs, 7,740 provenance
  assays, 228 papers.
- Splits `splits/ph/v0.1.0/cross_paper.json`: 3 repeats × 5 folds over the union of
  papers in BOTH files (24 papers carry both labels), fold assignment identical in
  spirit to the temperature task (`build_splits` reused, base_seed 0).
- Aggregation: out-of-fold predictions pooled within a repeat, metrics per repeat,
  mean ± sd across repeats (`pool_within_repeat_then_average`, unchanged).

## 6. Leakage rules (enforced, not assumed)

- `PH_OUTCOME_FIELDS` stripped from every prediction sample: `best_ph`,
  `tested_ph_values` (on PAZY rows it IS the swept range whose argmax is the answer),
  `label_source`, `optimum_type`, `near_tie`, `preferred`, `comparison_weight`.
  Identifiers (`id`, `paper_id`, `doi`, `paper_year`, `experiment_id`) stripped;
  `enzyme_id` kept (embedding join key, temperature precedent).
- The assay `ph` column is not a feature anywhere in the dataset (schema test).
- `check_no_leakage` runs on every one of the 15 folds (test `test_every_fold_is_leak_free_on_real_data`).
- Sequences: A rows carry real PlasticDB sequences; PAZY rows only via exact
  name+DOI match (flagged). Models must not require sequences.
- Per-fold limits (unchanged): 1,800 s train / 600 s predict / 8,192 MB.

## 7. Governance

- `benchmark/ph_config.yaml` is frozen once `ph_v0.2` results are published; any change
  (grid, tolerances, groups, weights, splits) means a new `protocol_version`.
- 0.x trial designation: the pH task extends the corpus with a new label type; it
  supersedes no published version and shares no leaderboard with the temperature task.
- Cross-task contamination guard: temperature files, splits, results and CI defaults
  are untouched; the pH task reads only `dataset/ph/`, `splits/ph/`, and shared
  feature artifacts (`features/enzyme_embeddings.parquet`).

## 8. Changelog

**ph_v0.1 → ph_v0.2** (made before first publication; nothing was committed under
ph_v0.1). Dataset, grid, tolerance, macro groups and splits are unchanged. Two changes,
both addressing the same problem: on a label set this concentrated (75% of records are
PET), the ph_v0.1 leaderboard spanned only 1.7 points across all three baselines and
the best model led the polymer-only prior by +0.10 — well inside the ±0.7–1.2
repeat-to-repeat noise, so "improved over the baseline" was not readable.

1. **Score re-weighted to the first two recommendations**
   (.35/.15/.05/.25/.15/.05; was .30/.15/.15/.20/.10/.10). Rationale: micro top-3 is
   nearly a constant on pH (0.80–0.84 for every baseline — the concentrated mass makes
   three blanket picks easy), so ph_v0.1 paid 25% of the score for a metric that could
   not discriminate. The first two picks do differ; the weight now follows the signal.
   Effect on the shipped baselines: ensemble-vs-prior lead +0.10 → +0.47; the board
   spread stays ~1.5 points — the residual compression is real (the models ARE close),
   not an artefact of the weights.
2. **Baseline-referenced leaderboard columns.** `leaderboard.reference_submission`
   names the polymer-only prior as 'par'. Every model carries `lift_over_prior`
   (score difference, same folds) and `skill_vs_prior` (lift / (100 − reference
   score) = share of the remaining headroom captured), ranked boards of their own,
   per-group top-3 deltas in the site detail view, and the reference row is pinned
   and styled on the site.

## Status

Protocol implemented and pinned by tests; evaluator CLI wiring (`--task ph`) lands in
Phase 7 together with the leaderboard/site extension. Baseline model work (Phases 4–6)
can start immediately against this spec.
