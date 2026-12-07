# PHASE 12 — Measured-activity scoring protocol (ph_v0.5)

Supersedes the continuous-regression ph_v0.5 protocol that was built, evaluated and
briefly published on 2026-12-03 and then deleted at the maintainer's decision (it was
never meant to persist; its commits survive only on the local branch `ph_v0.5-archive`,
and the remote history was force-reset to `4705d8d`). The activity protocol takes the
`ph_v0.5` name and the `results/ph/v0.4.0/` results directory: the deleted regression
results are not archived anywhere public and the board they produced was never a
published baseline. Everything else about ph_v0.5 — the one-continuous-pH prediction
contract, the dataset (`ph v0.2.0`), the splits, the folds, the runtime limits — is
unchanged from that deleted work and from ph_v0.4 before it. Only the SCORE changed:
pH error is out, measured activity is in.

## 1. What changed, and why

Under ph_v0.4 (and the deleted regression variant) a prediction was judged by its
distance to a stored `best_ph` label. That label is often an argmax over a measured
sweep, and 54% of the sweep-derived optima are *boundary maxima*: the measured maximum
sits at (or past) the edge of the swept pH range, so the "true" peak may lie outside
the range entirely. Distance-to-argmax punishes a model for exactly the behaviour the
chemistry rewards — landing on the measured edge point whose activity is maximal — and
it treats a half-pH miss on a flat curve the same as a half-pH miss on a spike.

The ph_v0.5 score instead asks the operational question: **if an experiment were run
at the model's recommended pH, how much of the measured peak activity would it
retain?** Each scoreable record ships its own measured activity-vs-pH curve (the very
points its label was derived from), so the prediction is read off that curve — snapped
to the nearest MEASURED pH, never interpolated — and graded by the fraction of the
curve's peak activity it retains. A near-miss past a boundary maximum is graded by the
measured dose-response; a miss on a sharp curve costs almost everything (median
weakest/peak ratio 0.111); a miss on a flat curve costs little. Error cost is whatever
the chemistry says it is, per record.

## 2. The ph_v0.5 score

    retention_i = A_i( snap(pred_i) ) / max(A_i)
    Score       = 100 * mean over scoreable papers p of
                        ( mean over scoreable records i in p of retention_i )

- `snap` = nearest measured pH of record i's OWN curve; ties resolve to the LOWER pH
  (deterministic; `benchmark.ph_soft_metrics.activity_retention`, battle-tested as the
  ph_v0.4 diagnostic). Activity is only ever read at a pH that was measured — no
  interpolation, no fabricated points.
- A record is SCOREABLE when its experiment has a measured curve with >= 2 points and
  a positive peak. Records that cannot support scoring are counted
  (`n_curves_unusable`), never silently dropped.
- The score is the paper-macro mean of retention (each paper one vote). Retention lies
  in [min/max measured, 1]; a model naming every measured peak scores exactly 100.
- pH-error diagnostics (MAE, RMSE, Balanced MAE, R2, Pearson, Spearman) are computed
  on all 1,983 records and reported everywhere, but they do not enter the score.
- Score bounds are validated twice: `ph_activity_score` raises on a retention outside
  [0, 1], and `scripts/verify_ph_results.py` re-checks the bound on every result file
  before publication.

## 3. Curve coverage — the audit (performed before freezing)

Every optimal record was checked against both extraction artifacts on dataset v0.2.0:

| label_source | records | measured curve | source of the curve |
|---|---|---|---|
| `B_plasticdb_series` | 1,149 | yes, all | replicate-averaged series shipped IN-ROW (`provenance.experiment_ph_values` / `experiment_mean_values`) |
| `C_pazy_series` | 365 | yes, all | PAZY provenance artifact `dataset/pazy_openplastic_candidate/ph_series_labels.json`, joined by `experiment_id` |
| `A_reported` | 469 | none anywhere | reported single value; no sweep was digitized |

Total: **1,514 of 1,983 records (76.3%) are scoreable, across 95 papers.** The
cross-paper folds partition every paper exactly once per repeat, so each pooled repeat
scores the same 1,514 records over the same 95 papers (pinned by a test). The A_reported
records are predicted and appear in every pH-error diagnostic, but carry no measured
curve and are never scored — the score only ever reads activity someone measured.

Curve shape (audited over the 1,514 curves): lengths 3–16 points (1,007 curves have 4;
the C_pazy_series standard requires >= 3 distinct pH values); 1,966 of 6,798 measured
points sit on integer pH. Measured peaks concentrate at pH 6 (452), 8 (797) and 9 (152).
All 1,514 curves have a strictly positive peak, so retention is defined for every
scoreable record (the deleted variant's 47-record numeric-id join found only 46 usable
 PlasticDB matches — the in-row provenance is the correct, complete source).

Boundary composition of the scoreable set: 753 `boundary_high`, 698 `interior`,
63 `boundary_low` (54% boundary), 38 flagged `near_tie`. This is precisely the
composition that motivated the score: a boundary maximum's label is a censoring
artifact, and retention is the metric that degrades gracefully when the peak lies
outside the sweep.

## 4. Aggregation — micro vs paper-macro (the concentration audit)

The scoreable records are extremely concentrated:

| paper | scoreable records | share |
|---|---|---|
| paper_1551 | 717 | 47.4% |
| paper_0259 | 300 | 19.8% |
| paper_0205 | 293 | 19.4% |
| rest (92 papers) | 204 | 13.5% |

A record-weighted (micro) mean would be a **three-paper benchmark**: the top-3 papers
hold 87% of the scoreable records. The score is therefore the mean over papers of
per-paper mean retention — every paper one vote, exactly the temperature benchmark's
paper-balancing philosophy. Micro retention is still computed and reported (leaderboard
column and per-model detail), and `retention_per_paper` ships in every result file so
any paper-level story can be told post hoc. Paper-level spread is reported as
`macro_retention_sd_papers`.

## 5. Floors and sanity anchors (computed before freezing)

Constant-predictor floors on the full scoreable set (retention, paper-macro / micro):

| constant pH | paper-macro | micro |
|---|---|---|
| 7.0 | 0.628 | 0.639 |
| 7.5 | 0.648 | 0.712 |
| 8.0 | 0.756 | 0.720 |

Oracle (naming each measured peak): 100.00. The floor is high because measured peaks
concentrate at pH 6–8, but the spread is real (micro retention 0.639–0.756 across
constants) and curves are sharp enough (median weakest/peak ratio 0.111, 10th
percentile 0.000) that wrong-side predictions are punished hard. All four submissions
were re-evaluated under the final formula; the official numbers live in
`results/ph/v0.4.0/` and the leaderboard.

## 6. Leakage audit (specific to this protocol)

Scoring reads each record's measured curve, so the curve itself must never reach a
model. Under ph_v0.4 this was a latent non-issue; under ph_v0.5 it would be fatal,
because the B_plasticdb_series rows ship the curve **in-row** in `provenance`, and a
model that read it could name the measured peak and score a guaranteed 100. Fixes,
all pinned by tests:

- `to_prediction_sample` now strips `provenance` wholesale (the curve fields lived
  there; nothing else in it is a legitimate input — `assay_temperature_c` is already a
  schema feature, and no submission model read `provenance`).
- `experiment_id` (the join key to the PAZY artifact) was already stripped as an
  identifier field; `tested_ph_values` (the swept range behind the label) was already
  an outcome field.
- The cleanliness test now greps the ENTIRE serialized sample for
  `experiment_ph_values` / `experiment_mean_values` / `tested_ph_values`.

## 7. Mechanics kept from the validated ph_v0.4 pipeline

Dataset `ph v0.2.0` and its card; anchored cross-paper splits
(`splits/ph/v0.2.0/cross_paper.json`, 3 repeats x 5 folds, papers partitioned exactly
once per repeat, leakage asserted on every fold); the 15-evaluation out-of-fold pooling
(`pool_within_repeat_then_average`); the runtime limits (1,800 s train / 600 s predict
per fold, 8 GB); the submission validator (continuous contract: one finite real number
in [0, 14], no grid, no rounding); the protocol-dispatch verifier (ph_v0.4 archives
re-verify under the frozen soft-accuracy blend, ph_v0.5 files under the activity
score); and the diagnostic pH groups (Acidic <5 / Middle 5-9 inclusive / Alkaline >9,
12/1,912/59 labels over 6/239/34 papers — audited in the deleted regression study and
kept as diagnostics only). The temperature task is untouched.

## 8. Frozen parameter list (ph_v0.5, activity)

- `score.kind: activity_retention_macro`, `scale: 100` — no weights, no tau.
- `activity.curve_min_points: 2`; `activity.snap: nearest_measured_ties_lower`.
- Scoreable set = B in-row curves + C PAZY-artifact curves (1,514 records / 95 papers).
- Aggregation: mean over scoreable papers of per-paper mean retention (paper-macro).
- Prediction contract: ONE continuous pH in [0, 14], no grid, no rounding.
- Results version `v0.4.0`; `results/ph/v0.3.0` and older remain frozen.

Changing any of these means a new protocol version and a new results directory.
