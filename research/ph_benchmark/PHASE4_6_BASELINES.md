# Phases 4–6 — pH baseline models (built + evaluated)

> Historical note: the scores below are the **ph_v0.1** weighting, superseded twice
> before the trial left trial status — by **ph_v0.2** (weights moved to the first two
> picks; baseline-referenced lift/skill columns added) and by **ph_v0.3** (Gaussian
> soft-accuracy blend after the metric study — see `PHASE11_METRIC_STUDY.md` and the
> `PHASE3_PROTOCOL.md` changelog). The accuracy metrics and MAEs are unchanged by
> re-weighting; only the score blend moved (55.50/55.40/53.82 → 50.22/49.75/48.74 →
> **49.27 prior / 49.18 ensemble / 47.81 kernel** under ph_v0.3 — note the prior and
> ensemble swap places and are a statistical tie under the soft score).

Official protocol runs (`python -m benchmark.ph_evaluate`, 3 repeats × 5 folds, all 15
evaluations, `splits/ph/v0.1.0/cross_paper.json`). Results in
`results/ph/v0.1.0/models/` (local artifacts; not committed pending publication
decision). Evaluator: `benchmark/ph_evaluate.py` (new; temperature evaluator untouched).

## Official scores (trial protocol ph_v0.1, dataset ph v0.1.0)

| submission | OpenPlastic Score | micro top-1/2/3 | macro top-1/2/3 | top-1 MAE / RMSE (pH) | pairwise* |
|---|---:|---|---|---|---:|
| **ph_pairs_ensemble** | **55.50** | .411 / .612 / .824 | .392 / .583 / .796 | 0.977 / 1.275 | .659 |
| ph_baseline_prior | 55.40 | .406 / .592 / .835 | .389 / .576 / .831 | 0.986 / 1.340 | — |
| ph_reg_kernel | 53.82 | .387 / .618 / .796 | .371 / .589 / .770 | 1.001 / 1.298 | .642 |

*pairwise accuracy is the `score_ph` diagnostic; it never enters the score.

Per-fold spread across repeats is small (sd ≤ 0.01 on the headline metrics; the full
per-repeat tables are in the result JSONs).

## The three baselines

1. **`submissions/ph_baseline_prior/`** — the bar. Polymer-only greedy coverage of
   training labels (pH analogue of Baseline-PlasticOnly). No features, no pairs.
2. **`submissions/ph_reg_kernel/`** — pH port of the temperature website model:
   LightGBM L1 point regressor + residual kernel spread over the grid. Architecture and
   hyperparameters reused; **nothing temperature-trained is transferred** — retraining
   happens per fold on pH labels, residuals re-measured in pH units on held-back
   training papers (kernel width 0.5 pH = tolerance, as the temperature port used
   half the grid step).
3. **`submissions/ph_pairs_ensemble/`** — the only model that trains on the pairwise
   file: prior + regressor + a pair-trained utility u(features, ph) (LightGBM binary on
   both orderings of every comparison, `comparison_weight` as sample weight). Blend
   weights are SELECTED on held-back training papers (fixed candidate list, top-3
   coverage objective), then components retrain on all data. Deterministic.

## Findings

- **The prior is a strong bar.** 55.40 with polymer-only counts. Two structural reasons:
  (a) pH labels concentrate harder than temperature ones (834 optima, 75 % inside two
  macro groups; PET alone carries 75 % of records); (b) greedy coverage exploits the
  tolerance structure — grid point 8.0 covers every label in [7.5, 8.5], and PET's mass
  at 7.5 (n=115) + 8.0 (n=108) + 8.5 (n=27) makes 8.0 the top recommendation even though
  9.0 is the modal value (n=154). Verified by hand: not a bug, it is what coverage means.
- **Features did not beat the prior out-of-fold** (reg_kernel 53.82 < 55.40). Honest
  negative result for a 228-paper dataset with heavy missingness on the PAZY side; the
  regressor's pairwise read (0.642) shows the features do carry ordinal signal.
- **The tails are the headroom**, exactly mirroring the temperature benchmark's guidance:
  pooled over folds, top-1 accuracy on the acidic group (≤6.5) is 0.8–2 % and on the
  strongly-alkaline group (>8.5) 8–12 %, while mildly-alkaline sits at 82–88 %. All
  baselines recommend the PET-centred (8, 9, 6/7) triple almost everywhere.
- **The pairwise file pays off modestly but measurably**: the pairs component lifts the
  ensemble above the prior (55.50 vs 55.40) and gives the best pairwise accuracy (0.659
  vs 0.642). Selected blend weights are prior-heavy per fold (e.g. 0.5/0.2/0.3 and
  0.6/0.2/0.2 on repeat-0 folds 0 and 4), i.e. the pair-trained utility contributes
  ~20–30 %.
- **Interior-only diagnostics** (protocol §4 reporting rule; n=516 of 834): prior
  top-1 0.372 / top-3 0.812 — boundary maxima are slightly easier than interior ones for
  all three models (the boundary mass sits at the distribution centre).
- Runtime is negligible (≤ 1.1 s train per fold, ≤ 0.2 s predict) — 4+ orders of
  magnitude inside the 1,800 s / 600 s limits.

## Interface notes for future submissions

- `train(optimal_data, pairwise_data)` receives pH rows: `best_ph` (target), 29
  features, `paper_id` for internal paper holdbacks; pairwise rows carry `ph_1`, `ph_2`,
  `preferred` (1|2), `comparison_weight`.
- `predict(model, sample)` must return 3 DISTINCT grid pH values (integers 3–11),
  best first; validated per prediction (`benchmark.ph_task.validate_ph_prediction`).
- Optional `score_ph(model, sample, ph)` adds the pairwise diagnostic column.
- Sample-leakage guard enforced every fold (`validate_sample_is_clean` against
  `PH_OUTCOME_FIELDS`); leakage check `check_no_leakage` runs on all 15 folds.

## Infrastructure added

- `benchmark/ph_evaluate.py` — pH protocol runner (separate module; shares
  `benchmark.metrics`, `benchmark.splits`, the scoring blend, and the validators; the
  frozen temperature evaluator is not modified). Writes
  `results/ph/<version>/models/<name>.json`, including `interior_only` and
  `by_optimum_type` / `by_ph_group` breakdowns.
- Baseline submissions as above (each with metadata.json + README.md; the two LGB
  models ship requirements.txt).

Pending for later phases: `tools/validate_ph_submission.py` (fixture validator for CI —
the temperature validator rejects pH models by design, its fixtures use the temperature
grid), leaderboard/website wiring, CI workflow (Phases 7–9).
