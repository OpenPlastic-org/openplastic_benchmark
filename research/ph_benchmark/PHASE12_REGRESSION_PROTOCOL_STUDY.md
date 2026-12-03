# PHASE 12 — Continuous regression scoring protocol (ph_v0.5)

Status: **validated, frozen into `benchmark/ph_config.yaml` (protocol `ph_v0.5`,
results `results/ph/v0.4.0/`)**. This document records the evidence behind every frozen
number, per the protocol-change rule: the audit ran *before* any ph_v0.5 result existed,
and nothing here was revisited afterwards.

Preceded by `PHASE11_METRIC_STUDY.md` (the ph_v0.3/ph_v0.4 soft-accuracy blend, now
superseded in the active protocol; its archive `results/ph/v0.3.0/` is frozen).

## 1. What changed, and why

Directive: replace the top-K/soft-accuracy evaluation with continuous regression
evaluation while keeping a single 0–100 OpenPlastic pH Score. Concretely, ph_v0.5

| | ph_v0.4 (superseded) | ph_v0.5 (active) |
|---|---|---|
| Prediction | 3 distinct grid values (0.5-step grid 3–11) | **one continuous pH value** |
| Rounding | implicit (grid) | **none — scored exactly as returned** |
| Metrics | micro/macro top-K, Gaussian soft, pairwise, retention | **MAE, RMSE, Balanced MAE, R², Pearson, Spearman** (+ retention diagnostic) |
| Score | soft blend (micro/paper-macro/top-3/pairwise) | **regression-exp blend (below)** |
| Empty groups | n/a | skipped, **reported explicitly** |

The dataset (`dataset/ph/v0.2.0`), the cross-paper splits
(`splits/ph/v0.2.0/cross_paper.json`), the fold structure (3 repeats × 5 folds, papers
held out) and the within-repeat pooling are all unchanged. The temperature benchmark is
untouched. The score formula is a **new OpenPlastic scoring formula inspired by
continuous regression evaluation — it is not the EpHod scoring formula**, and no EpHod
component (weights, data, code) enters the benchmark.

## 2. The ph_v0.5 score

```
Score = 100 * ( 0.50 * exp(-MAE/tau) + 0.30 * exp(-RMSE/tau)
                + 0.20 * exp(-BalancedMAE/tau) ),      tau = 1.0 pH
```

Validation performed (unit-tested in `tests/test_ph_protocol.py`):

- **Bounds.** Every exponential is in (0, 1] for non-negative errors and the weights
  sum to 1.0, so the score lies in (0, 100]. Exactly 100 requires every error to be 0.
  The 4-decimal reporting round can reach 0.0 only for absurd errors (exp(−100) scale).
- **Monotonicity.** Finite-difference checks confirm the score decreases in each of
  MAE, RMSE and Balanced MAE holding the others fixed.
- **Calibration.** A perfect predictor scores 100; a constant global-median predictor
  (pH 7.5) scores **34.35** (MAE 0.800, RMSE 1.101, BMAE 2.354) — the practical floor.
- **NaN discipline.** A missing/NaN error metric makes the score undefined rather than
  silently renormalising (strictness inherited from the temperature scorer).
- **τ = 1.0** sets the scale: one pH unit of error decays a term to e⁻¹ ≈ 0.37. Frozen;
  never to be revisited per-model or after results exist.

One label-side fact worth recording: 1,951 of 1,983 labels (98.4%) sit on the 0.5 pH
grid and labels span 2.5–11.0, but 32 labels are not grid halves — under ph_v0.4 those
could never be hit exactly; under ph_v0.5 no prediction is penalised or snapped by a
grid. Models remain free to return any finite value in the physical pH scale [0, 14]
(the window is a unit-error guard at validation time, not a scoring clamp).

## 3. Balanced-MAE groups — the audit (performed before freezing)

Candidate cuts from the directive: **Acidic < 5, Middle 5–9 (inclusive), Alkaline > 9**.
Counts on the shipped v0.2.0 dataset (1,983 optima, 301 papers):

| scheme | group | labels | share | papers |
|---|---|---:|---:|---:|
| **A (adopted)** | acidic (<5) | **12** | 0.6% | **6** |
| | middle ([5, 9]) | **1,912** | 96.4% | **239** |
| | alkaline (>9) | **59** | 3.0% | **34** |
| B (6.5 cut) | <6.5 / [6.5,9] / >9 | 257 / 1,667 / 59 | | 36 / 225 / 34 |
| C (legacy 3-merge) | <6.5 / [6.5,8.5] / >8.5 | 257 / 1,402 / 324 | | 36 / 184 / 96 |
| (ph_v0.4 reference) | 4 legacy groups | 532 / 788 / 339 / 324 | | 47 / 78 / 129 / 96 |

Boundary mass (exact label counts): pH 5.0 → 10 labels (Middle), pH 9.0 → 264 labels
(Middle); the alkaline group starts strictly above 9 (9.1, 9.2, 9.5, 9.7, 10.0, 10.5,
11.0 labels).

Findings:

1. **Scheme A's acidic group is tiny** — 12 labels from 6 papers. All four existing
   models miss those points by ~4 pH (they predict near-neutral values), so the acidic
   term is a large, nearly-constant offset under scheme A and discriminates between
   models far less than under B or C.
2. **Model ranking is invariant to the choice.** Score previews (below) give the same
   order — ensemble > kernel > prior > RLAT — under all three schemes; only absolute
   scores move (A: 29–33, B: 32–36, C: 32–37).
3. **Decision (user-confirmed, before any ph_v0.5 result existed): adopt scheme A
   verbatim.** The cuts are chemically meaningful, they were the directive's proposal,
   and re-cutting them would have raised every model's score — indistinguishable in
   kind from tuning. The small acidic group is documented as a data property here and
   in the config, per-group MAEs are reported in every result file
   (`balanced_mae_per_group`), so anyone can recompute alternatives from published
   predictions.

**Empty-group policy (explicit, never silent).** Balanced MAE averages per-group MAEs
with equal weight over *non-empty* groups; an empty group carries no information and is
not scored as a failure (same policy as the temperature task's macro metrics), but it is
reported: `balanced_mae_per_group` (n and MAE per group) and
`balanced_mae_empty_groups` in every metrics dict. In the official protocol this never
triggers: the shipped folds partition all 301 papers exactly once per repeat, so each
pooled repeat covers all 1,983 labels and every group is populated (verified per repeat;
unit-tested). Per-fold diagnostics *can* see empty groups (some single folds have no
acidic test label), which is exactly why balanced metrics are computed on pooled
predictions only.

## 4. What the new metrics say (preview on ph_v0.4 artifacts)

Preview computed on the frozen ph_v0.4 result files' stored top-1 predictions
(grid-rounded, repeat-0 pooled; all 1,983 labels) — an approximation of these models
under the new contract, run **before** freezing to validate formula behaviour:

| model | MAE | RMSE | R² | Pearson | Spearman | BMAE (A) | Score (A) |
|---|---:|---:|---:|---:|---:|---:|---:|
| pH-PairsEnsemble | 0.84 | 1.16 | −0.10 | 0.13 | 0.10 | 2.33 | 33.06 |
| pH-RegKernel | 0.92 | 1.19 | −0.18 | 0.10 | 0.11 | 2.23 | 31.18 |
| pH-Baseline-Prior | 0.90 | 1.24 | −0.27 | −0.02 | −0.09 | 2.44 | 30.80 |
| OpenPlastic-RLAT | 0.97 | 1.29 | −0.38 | 0.08 | 0.09 | 2.30 | 29.18 |
| *constant pH 7.5* | *0.80* | *1.10* | *0 (by construction)* | *—* | *—* | *2.35* | *34.35* |

Honest reading, recorded before the official ph_v0.5 runs: on pooled micro accuracy
**none of the four existing models beat the trivial constant-median predictor** — the
concentrated label distribution (96% of labels in [5, 9]) rewards it, while the
polymer/ranking gains the models do make showed up under the old paper-balanced soft
metrics, which the new protocol no longer credits. R² is negative for all four (their
squared error exceeds label variance) and rank correlations are near zero. The ph_v0.4
leaderboard order (ensemble 50.81 > kernel 50.31 > prior 47.97 > RLAT 45.54) is **not
comparable** to ph_v0.5 scores — different metric family, different scale.

### 4.1 Official ph_v0.5 outcome (recorded, not acted on)

The full 3 repeats × 5 folds runs confirmed the preview's prediction exactly — the
polymer-only prior tops the board. The protocol was **not** touched after these runs;
they are recorded here only as the outcome under the frozen rules:

| model | Score | MAE | RMSE | BMAE | R² | Spearman |
|---|---:|---:|---:|---:|---:|---:|
| pH-Baseline-Prior | **35.05 ± 0.08** | 0.780 | 1.092 | 2.276 | 0.016 | 0.145 |
| pH-PairsEnsemble | 33.77 ± 0.51 | 0.831 | 1.110 | 2.247 | −0.019 | 0.189 |
| pH-RegKernel | 33.25 ± 0.40 | 0.865 | 1.096 | 2.218 | 0.008 | 0.262 |
| OpenPlastic-RLAT | 26.98 ± 2.26 | 1.061 | 1.354 | 2.337 | −0.520 | 0.083 |

Every pooled repeat covered all 1,983 labels with all three groups populated
(acidic n=12, middle n=1,912, alkaline n=59), so the empty-group policy never fired in
an official run. This is the benchmark's honest state under pure regression scoring:
the label distribution dominates pooled MAE, the per-group MAEs
(`balanced_mae_per_group` in every result file) show where models actually differ
(e.g. prior: acidic 4.29 / middle 0.73 / alkaline 1.82), and beating the polymer median
on all groups simultaneously is the open problem.

## 5. Mechanics kept from the validated ph_v0.4 pipeline

- 3 repeats × 5 folds, papers held out; `check_no_leakage` on every fold.
- Out-of-fold predictions pooled within a repeat (one prediction per label per repeat);
  metrics computed on the pooled set; per-repeat values averaged, spread reported as
  `_sd`. The reported score is the score of the averaged metrics;
  `openplastic_score_sd` is the spread of per-repeat scores.
- Runtime/memory limits unchanged (1800 s train / 600 s predict / 8 GB per fold).
- Activity retention stays as an unscored diagnostic (single prediction snapped to the
  nearest *measured* pH on PAZY provenance curves).
- Immutability: `results/ph/v0.3.0/` (ph_v0.4) and older archives are frozen and remain
  verifiable — `tools/verify_ph_results.py` dispatches on each file's own
  `protocol_version` (ph_v0.4 → the pinned legacy blend; ph_v0.5+ → the current config).

## 6. Frozen parameter list (ph_v0.5)

| parameter | value |
|---|---|
| prediction contract | one continuous value, finite, in [0, 14] pH |
| score weights | MAE 0.50, RMSE 0.30, Balanced MAE 0.20 |
| tau | 1.0 pH |
| balanced groups | Acidic [0, 5), Middle [5, 9], Alkaline (9, 14] |
| empty-group policy | skip, renormalise over non-empty, report explicitly |
| aggregation | pool within repeat, then average across 3 repeats |
| reference model | pH-Baseline-Prior (lift / headroom columns) |
