# Phase 3 — Optimal-pH evaluation protocol (`ph_v0.4`, trial)

Normative spec for the pH task. Bindings live in `benchmark/ph_config.yaml` +
`benchmark/ph_task.py`; tests in `tests/test_ph_protocol.py` (30, all passing).
The temperature protocol (`benchmark/config.yaml`, protocol v1.0) is untouched.
History: ph_v0.2 (initial hard top-K) → ph_v0.3 (soft blend, metric study) →
**ph_v0.4 (combined dataset + half-step prediction grid, current)**.

## 1. Task

Given pre-experiment features for one enzyme/organism–polymer pairing, return the **3
most promising pH values** for the degradation assay, best first, from the grid
**pH 3–11 in 0.5 steps**. Values must be distinct, on-grid, finite (validated per
prediction, `validate_ph_prediction`).

Interface (identical shape to the temperature task):
`train(optimal_data, pairwise_data)` → model; `predict(model, sample)` → 3 pH values.
Optional: `score_ph(model, sample, ph)` for the pairwise diagnostic, mirroring
`score_temperature`.

## 2. Grid and tolerance

| parameter | value | rationale |
|---|---|---|
| `ph_grid` | 3…11 step **0.5** (17 points, ph_v0.4) | 98.4 % of the 1,983 shipped optima lie exactly on this grid (60.5 % are exact half-steps that the integer grid could never name); mean distance from an optimum to the nearest grid point drops 0.31 → 0.004. The original integer grid (ph_v0.2/ph_v0.3) still guards the recommendation logic — three adjacent picks remain one answer dressed as three — so models are still expected to spread their three values; the grid change removes the labelling artefact, not the adjacency discipline |
| `tolerance_ph` | 0.5 (absolute, unchanged) | the right candidate was named — now exactly one grid step instead of half of one |
| `secondary_tolerance_ph` | 1.0 (absolute, unchanged) | two grid steps; reported as `acc_within_1ph_top1/top3` |
| labels outside grid | 4 of 1,983 | all at pH 2.5, within tolerance of grid point 3.0; nothing is clipped or dropped |

Rejected alternatives for ph_v0.4: a 0.25 grid (21→33 points; tolerances would
straddle non-grid fractions, and the earlier temperature argument against sub-step
adjacency applies even more strongly), and shrinking `tolerance_ph` to 0.25 to
"compensate" the finer grid (that would break score comparability with the published
ph_v0.2/ph_v0.3 boards, which the freeze rule forbids).

## 3. Macro groups (bounds frozen for ph_v0.1)

Bounds `(min, max]`, matching `metrics.group_of` — frozen since ph_v0.1; only the
underlying counts move with the dataset:

| group | range | v0.1.0 records/papers | v0.2.0 records/papers |
|---|---|---:|---:|
| `acidic` | ≤ 6.5 | 167 / 32 | 532 / 47 |
| `near_neutral` | 6.5–7.5 | 227 / 60 | 788 / 78 |
| `mildly_alkaline` | 7.5–8.5 | 211 / 109 | 339 / 129 |
| `alkaline` | > 8.5 | 229 / 76 | 324 / 96 |

Policy inherited from the temperature protocol: every group ≥ 60 records from ≥ 30
independent papers. Rejected alternatives (all computed on the shipped v0.1.0 set):
the biochemically tidier `≤6.0 / 6.5–7.5 / ≥8.0` split fails the policy (acidic: 23
papers); `≤6.5 / 7.0–8.0 / ≥8.5` (3 groups) and `≤6.5 / 7.0–8.5 / ≥9.0` also satisfy
the policy but drop to 3 groups, changing the score's macro structure for no gain;
the 4-group `≤6.0 / 6.5–7.0 / 7.5–8.0 / ≥8.5` fails on the first group (23 papers).

## 4. Score and metrics

**OpenPlastic Score** — a Gaussian soft-accuracy blend since ph_v0.3 (the metric study
[`PHASE11_METRIC_STUDY.md`](PHASE11_METRIC_STUDY.md) evaluated the alternatives on
stored out-of-fold predictions; see the changelog for why hard top-K was replaced):

```
0.40·micro_soft + 0.30·paper_macro_soft + 0.20·soft_top3
+ 0.10·pairwise_accuracy_exp_balanced                          (× 100)
```

A recommendation p against true pH y scores `S = exp(−(p−y)² / 2σ²)` with
**σ = 0.5 pH = one label-grid step** (96.9% of labels are quantized to 0.5; σ is the
smallest value at which a constant naming the three most frequent labels cannot beat
every real model, and rankings are stable for any σ in [0.5, 1.0]). Soft-Top-K takes
the best S among the first K picks. 70% of the score rides on the first
recommendation; *paper-macro* averaging weighs every paper equally (two papers
contribute 44.6% of rows). The pairwise term scores the preference implied by the
recommendation order over each held-out within-experiment comparison, weighted per
comparison and averaged per experiment; pairs where neither tested pH is recommended
are excluded and the resolved share is reported (`pairwise_resolved_share`, ~57%).
A model that resolves no comparison drops that term and the rest renormalise.

Legacy hard metrics are still computed and reported everywhere but no longer enter
the score: micro/macro top-1/2/3 with tolerance, top-1 MAE and RMSE, macro top-1 MAE,
top-2/3 min-MAE, secondary-tolerance accuracies, per-polymer / per-label-source /
per-group breakdowns (all shared `benchmark/metrics.py`, unchanged). Additionally
reported: group-macro soft accuracy, activity retention/regret of the top-1
recommendation on measured PAZY activity curves (snapped to the nearest measured pH —
never interpolated, never fabricated) and the optional `score_ph` pairwise diagnostic.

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

- `benchmark/ph_config.yaml` is frozen once `ph_v0.3` results are published; any change
  (grid, tolerances, groups, weights, sigma, splits) means a new `protocol_version`.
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

**ph_v0.2 → ph_v0.3** (approved after the metric study, same day; dataset, grid,
tolerance, macro groups and splits unchanged again). The study
([`PHASE11_METRIC_STUDY.md`](PHASE11_METRIC_STUDY.md)) scored the stored out-of-fold
predictions of all three baselines plus two simulated constants under each candidate
metric — identical predictions, so every difference is the metric's. Decisive
evidence:

- **Exact (traditional) top-K is invalid here**: the constant recommending the three
  most frequent labels (9/8/7.5) beats every real model on exact top-1/2/3 —
  frequency gaming is optimal on a set where pH 9.0 alone is ~24% of mass.
- **R² is negative for every system** (best −0.11) and **median absolute error is
  degenerate** (exactly 1.0 pH for every system, every repeat). Both stay reported
  as diagnostics, never scored.
- **σ = 0.25 is narrower than the labels**: at σ = 0.25 the soft metric reproduces
  the exact-match pathology (the modal constant leads again); at σ ≥ 0.5 the models
  separate from constants by +5 to +14 points and rankings are stable (Kendall
  τ = 0.8–1.0 across σ ∈ [0.5, 1.0]). σ = 0.5 = one label step is adopted.
- **Two papers contribute 44.6% of rows** (26.6% + 18.0%), so 30% of the score moves
  to paper-macro averaging; leave-largest-paper-out shifts models by +1.6 to +2.2
  without reordering anyone.

Changes:

1. **Score replaced by the soft blend** (0.40 micro / 0.30 paper-macro / 0.20
   soft-top-3 / 0.10 experiment-balanced pairwise, σ = 0.5). Under it, models beat
   the modal constant decisively (P(Δ>0) ≤ 0.011) while the shipped baselines remain
   honestly pairwise-indistinguishable (prior − ensemble: +0.09 [−1.96, +1.35]).
   Official ph_v0.3 scores: prior 49.27, ensemble 49.18, kernel 47.81 — matching the
   study's projection exactly. Legacy hard top-K stays reported.
2. **New reported metrics**: experiment-balanced pairwise accuracy (+ resolvable
   share), group-macro soft accuracy, activity retention/regret on measured PAZY
   curves (top-1 snapped to the nearest measured pH; 365/365 curves usable; models
   retain ~0.61 of achievable activity — the constant 0.68, "bland is safe").
3. **Evaluator/verifier**: `ph_openplastic_score` (pH-specific blend with the
   documented pairwise renormalisation rule) is used by the evaluator and passed to
   the generic result verifier as `score_fn`; the temperature path is unchanged.
4. **Results versioning**: results get their own version axis (temperature precedent:
   `results/v1.0` → `results/v1.0.1`) — a results directory is bumped whenever the
   dataset *or* protocol changes, and each directory is self-describing via its JSON.
   `ph_config.yaml` gains `results_version: v0.2.0`; the evaluator, leaderboard
   builder, statistics and verifier default to it, while the dataset/split loading
   keeps using `dataset_version` (unchanged at v0.1.0). `results/ph/v0.1.0/` (ph_v0.2)
   is frozen and never written again; the leaderboard builder additionally refuses to
   mix result files from different dataset or protocol versions.

**ph_v0.3 → ph_v0.4** (combined complete-source dataset release; score, weights, σ,
tolerances and macro-group bounds unchanged). Dataset v0.1.0 → v0.2.0 —
([`PHASE12_COMBINED_DATA.md`](PHASE12_COMBINED_DATA.md) documents the full study):

1. **Dataset v0.2.0**: complete PlasticDB + complete PAZY. Adds
   `B_plasticdb_series` (1,149 optima + 17,022 pairs from condition-matched pH series
   reconstructed from PlasticDB `observations.csv` under the temperature pipeline's
   setting rules, pH swept, replicate-averaged cell means) and extends PAZY pairs from
   3,491 primary-readout to 4,421 all-readout comparisons (one experiment = one vote).
   Total: 1,983 optima (469 A + 1,149 B + 365 C) over 301 papers (was 834/228),
   21,443 pairs, plus a 47,979-row auxiliary `ph_activity.jsonl` (both databases) that
   is never labels, never scored, never in the splits.
2. **Prediction grid 3–11 step 0.5** (17 points). Rationale in §2: 60.5 % of shipped
   optima are exact half-steps the integer grid could not name; tolerances stay
   absolute so boards stay comparable. σ = 0.5 is now exactly one grid step.
3. **Anchored splits** (`splits/ph/v0.2.0/cross_paper.json`): every paper present in
   v0.1.0 keeps its exact (repeat, fold) assignment — 684/684 preserved — so existing
   test papers stay test papers; the 73 new papers are assigned deterministically into
   the currently-smallest folds. No paper moves between train and test across versions.
4. **Results v0.3.0**: full 3×5 re-evaluation of all three baselines into
   `results/ph/v0.3.0/`. Official scores: ensemble 50.81, kernel 50.31, prior 47.97
   (ph_v0.3: 49.18 / 47.81 / 49.27 — not comparable cell-for-cell: dataset, splits'
   paper pool, and grid all changed). `results/ph/v0.2.0/` is frozen.

## Status

Protocol `ph_v0.4` is frozen, implemented and pinned by tests (30 protocol/soft-metric
tests). The three official baselines were re-evaluated under it into
`results/ph/v0.3.0/` (3 repeats × 5 folds each, verified by `tools/verify_ph_results.py`);
the ph_v0.3 results in `results/ph/v0.2.0/` and ph_v0.2 results in `results/ph/v0.1.0/`
remain frozen as archives.
