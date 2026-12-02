# Phase 11 — Metric study for the optimal-pH evaluation protocol

**Status: ADOPTED.** The candidate below was approved and frozen as protocol
**`ph_v0.3`**; the official baselines were re-evaluated into
`results/ph/v0.2.0/` (dataset unchanged at v0.1.0; the ph_v0.2 results in
`results/ph/v0.1.0/` stay frozen as the archive). The official ph_v0.3 scores —
prior 49.27, ensemble 49.18, kernel 47.81 — match this study's projection exactly.
The analysis text is kept as written at study time (it refers to `ph_v0.3` as "the
candidate"); only this status header was added.

**How the evidence was produced.** No model was (re)trained. Every number below comes
from evaluating the **stored out-of-fold predictions** of the three official pH
baselines (`results/ph/v0.1.0/models/*.json`, 3 repeats × 834 cross-paper-held-out
records per model, identical folds) under alternative metrics, plus two *simulated*
constant-pH predictors evaluated on the identical rows. Because predictions are held
fixed, every metric difference is attributable to the metric, not to the split or the
model. Tooling: `benchmark/ph_soft_metrics.py` (metric library, 16 unit tests),
`tools/ph_metric_study.py` (runner), auto-generated tables in
[`metric_study/ph_metric_study_tables.md`](metric_study/ph_metric_study_tables.md),
raw JSON in `metric_study/ph_metric_study.json` (n_boot = 2000, seed = 0).

Prediction context worth keeping in mind: 96.9% of labels lie on the 0.5-pH grid;
the label mass is concentrated (pooled rows: pH 9.0 — 23.7%, 8.0 — 19.1%, 7.5 — 15.2%,
7.0 — 10.7%, 6.0 — 9.6%); 224 papers contribute, but **two papers are 44.6% of the
rows** (paper_0259: 26.6%, paper_0205: 18.0%).

---

## 1. Are Micro/Macro Top-K appropriate? (brief §1)

Headline battery, mean ± sd over the 3 repeats (full table: auto-generated §1):

| system | MAE | RMSE | R² (top-1) | exact top-1 | tol±0.5 top-1 | pairwise (res.) | retention |
|---|---:|---:|---:|---:|---:|---:|---:|
| pH-PairsEnsemble | 0.977 ± 0.025 | 1.275 | −0.112 ± 0.049 | 0.195 | 0.411 | 0.557 (56%) | 0.609 |
| pH-Baseline-Prior | 0.986 ± 0.032 | 1.340 | −0.230 ± 0.129 | 0.186 | 0.406 | 0.542 (57%) | 0.609 |
| pH-RegKernel | 1.001 ± 0.063 | 1.298 | −0.154 ± 0.133 | 0.186 | 0.387 | 0.546 (57%) | 0.606 |
| constant (modal 9/8/7.5) | 1.353 | 1.770 | −1.142 | **0.237** | 0.306 | **0.629** | **0.676** |
| constant (7/8/6) | 1.163 | 1.401 | −0.342 | 0.107 | 0.318 | 0.450 | 0.548 |

Findings:

1. **Exact (traditional) top-K fails a basic validity test here**: the modal constant
   beats every real model on exact top-1/2/3 (0.237 vs ≤ 0.195). A metric whose
   optimum strategy is "always name the three most frequent labels" rewards label
   frequency, not experiment-specific competence. The failure is structural: with
   ~24% of mass on one label, frequency gaming is the rational strategy.
2. **Tolerance top-K (the current semantics) does discriminate** — models lead the
   modal constant by ~10 points (0.387–0.411 vs 0.306) — but it is a cliff function:
   a recommendation 0.5 away scores 1, one 0.75 away scores 0, although both are one
   grid step from the truth (labels are quantized to 0.5).
3. **R² is negative for every pH system**, including the best (−0.112): predicting
   the mean label beats every top-1 recommendation in squared error. On a task whose
   answer is a *recommendation over a 9-value grid* against concentrated labels, R²
   measures calibration of a regression that no one is performing. Keep as a
   diagnostic (it usefully exposes the constant's badness: −1.14), never as a scored
   metric.
4. **Median absolute error is degenerate**: exactly 1.0 pH for every system in every
   repeat (>50% of |errors| sit on the 1-step mark). It cannot rank anything here.
5. **MAE and RMSE behave well** (models 0.98–1.00 vs constants 1.16–1.35) and are the
   only traditional metrics with a sane winner. RMSE additionally separates the
   ensemble (1.275) from the prior (1.340) — big errors hurt it more.
6. **Experiment-balanced pairwise** resolves only 56–57% of pairs for the models (a
   3-value recommendation cannot rank two pH values it did not name; rule used: a pair
   is resolved when at least one tested pH is recommended, unresolvable pairs are
   excluded and *coverage is reported*). It agrees with no other metric (Kendall τ =
   0.0 vs the candidate ranking) and — remarkably — the modal constant wins it (0.629):
   within measured pH-series, the higher-pH side is usually the more active one, which
   a 9/8/7.5 triple imitates for free. Verdict: legitimate *secondary* signal, too
   coarse to carry more than a small weight.
7. **Activity retention** (§5 below) is feasible for 365/365 PAZY experiments, needs no
   interpolation, and produces the study's most sobering number: following any model's
   top-1 rec captures only ~61% of the activity the same experiment achieves at its
   own optimum (median retention 0.69–0.72; the modal constant: 0.676 mean / 0.966
   median — being bland is *safe* when activity curves are sharply peaked).

**Conclusion of §1.** Micro/Macro Top-K with tolerance is defensible but blunt; exact
top-K, R² and MedAE are inappropriate as scored metrics on this label set; soft
accuracy (§2) keeps the graded semantics the tolerance metric is trying to approximate.

## 2. Gaussian soft accuracy and the choice of σ (brief §2)

`S(p, y; σ) = exp(−(p−y)² / (2σ²))`, Soft-Top-K = best S among the first K
recommendations. The analytical anchor (a perfect model evaluated against a label
displaced by a fixed offset — what each metric pays for *label-side* quantization):

| model = truth + offset | exact top-1 | tol±0.5 top-1 | soft σ=0.25 | soft σ=0.5 | soft σ=0.75 | soft σ=1.0 |
|---|---:|---:|---:|---:|---:|---:|
| offset 0.00 | 1.00 | 1.00 | 1.000 | 1.000 | 1.000 | 1.000 |
| offset 0.25 | 0.00 | 1.00 | 0.607 | 0.882 | 0.946 | 0.969 |
| offset 0.50 | 0.00 | 1.00 | 0.135 | 0.607 | 0.801 | 0.882 |

Empirical σ-sweep on stored predictions (micro soft top-1; auto-generated §2 has all
families):

| system | σ=0.25 | σ=0.5 | σ=0.75 | σ=1.0 |
|---|---:|---:|---:|---:|
| PairsEnsemble | 0.230 | **0.377** | 0.520 | 0.629 |
| Baseline-Prior | 0.223 | 0.376 | 0.526 | 0.637 |
| RegKernel | 0.220 | 0.362 | 0.508 | 0.620 |
| constant modal | **0.248** | 0.311 | 0.407 | 0.500 |

The decisive observation: **at σ = 0.25 the modal constant leads every real model** —
σ = 0.25 is so narrow relative to the 0.5 label quantization that it reproduces the
exact-match regime and its frequency-gaming pathology (the top-1 sits exactly on a
popular label most of the time). At σ ≥ 0.5 the models separate from the constants.
System rankings are stable across σ ∈ {0.5, 0.75, 1.0} (Kendall τ vs the σ = 0.5
candidate ranking: 0.8–1.0 for every soft family), so nothing in that range is
score-driven.

The error-bucket profile of the ensemble top-1 shows what each σ *means* on real
errors: 19.7% of records are exact, 20.5% sit in (0.25, 0.5], 31.3% in (0.75, 1.0],
21.1% beyond 1.5. σ = 0.5 pays those bands 1.00 / 0.61 / 0.14 / 0.00 — a smooth,
strictly-decaying version of the current tolerance cliff. σ = 0.75 would pay a full
grid-step error 0.42 — blurring a distinction the task definition still cares about;
σ = 0.25 would pay a half-step error 0.14 — harsher than the labels themselves can
support (labels are rounded to 0.5).

**Recommendation: σ = 0.5** — one label-grid step. Justification: (a) matches the
0.5-pH label resolution (96.9% of labels); (b) it is the *smallest* σ at which soft
accuracy escapes the constant-wins regime — a boundary set by data properties, not by
the leaderboard; (c) rankings are insensitive to the choice within σ ∈ [0.5, 1.0], so
the choice is not doing hidden work; (d) σ = 0.25 is rejected on the structural
evidence above, not on its score (it happens to *lower* the models' scores too).

## 3. Paper-balanced evaluation (brief §3)

Averaging schemes compared at σ = 0.5 (auto-generated §2):

| system | micro (sample) | paper-macro (per-paper mean) | group-macro (per-pH-group) |
|---|---:|---:|---:|
| PairsEnsemble | 0.377 | 0.462 | 0.361 |
| Baseline-Prior | 0.376 | 0.469 | 0.360 |
| RegKernel | 0.362 | 0.456 | 0.347 |
| constant modal | 0.311 | 0.315 | 0.288 |

- **Dominance is real and large**: two papers are 44.6% of rows. Paper-macro exceeds
  micro by 8.5–9.4 points for the models (the constant's gap is 0.4 — a constant has
  no paper structure to hide). Removing the largest paper shifts every model's
  candidate score by +1.6 to +2.2 (they are *hurt* by it) without changing any order,
  while the modal constant *benefits* from it (−1.6). Paper-level averaging is
  therefore not cosmetic: micro alone would let one lab's sweep campaign decide the
  board.
- **Rare groups**: the acidic macro group (≤ 6.5; n=167 per repeat) is essentially
  unsolved — soft top-1 at σ = 0.5: ensemble 0.022, kernel 0.020, prior 0.007, modal
  constant 0.000. Meanwhile the prior's 0.819 on mildly-alkaline shows how group-macro
  exposes strategies micro hides. Group sizes (167/227/211/229 records from ≥ 32/60/109/76
  papers) are adequate, but per-group numbers stay noisy — they belong in the detail
  view, not the headline blend (the candidate uses paper-macro; group-macro remains a
  reported breakdown).
- **Small-sample uncertainty**: paper-clustered bootstrap (2000 draws, papers sampled
  with replacement, all rows of a paper moving together) gives 95% CIs of ±4–7 points
  on the candidate score — e.g. PairsEnsemble 49.18 [46.73, 55.17] at σ = 0.5. Any
  claimed improvement smaller than ~2 points is unreadable, which is exactly what the
  paired contrasts below measure properly.

## 4. Candidate scoring protocol (brief §4)

Candidate blend (per the brief; investigated, not established):

```
0.40·micro_soft(σ) + 0.30·paper_macro_soft(σ) + 0.20·soft_top3(σ) + 0.10·pairwise_exp_balanced   (× 100)
```

Candidate score at each σ (95% paper-bootstrap CI in the tables file §3–4):

| σ | PairsEnsemble | Baseline-Prior | RegKernel | const modal | const neutral |
|---|---:|---:|---:|---:|---:|
| 0.25 | 36.79 | 36.19 | 35.57 | 35.10 | 23.31 |
| **0.5** | **49.18** | **49.27** | **47.81** | 42.59 | 35.73 |
| 0.75 | 60.63 | 61.25 | 59.53 | 51.82 | 48.23 |

Paired paper-clustered contrasts (same paper draws for both systems, 2000 draws):

| contrast (A − B) | σ=0.25 | σ=0.5 | σ=0.75 |
|---|---|---|---|
| Prior − Ensemble | −0.59 [−2.38, +0.60] | +0.09 [−1.96, +1.35] | +0.62 [−1.34, +1.74] |
| Prior − RegKernel | +0.62 [−2.06, +2.41] | +1.46 [−1.48, +3.29] | +1.72 [−0.76, +3.39] |
| Ensemble − RegKernel | +1.21 [−0.43, +2.62] | +1.37 [−0.17, +2.62] | +1.10 [−0.18, +2.28] |
| *(any model) − const modal* | ≈ +0.5…+1.2 (n.s.) | **+5.2…+6.7 (P(Δ>0) ≤ 0.011)** | +8.4…+9.4 |

What the candidate protocol buys:

- **Models vs constants become separable** (≈ +6 points over the modal constant at
  σ = 0.5, P(Δ>0) ≤ 0.011; +13.5 over the neutral constant), while under the current
  hard score the modal constant already beats the models on exact top-1 — the failure
  mode §1 exposed is gone.
- **Model-vs-model differences stay honestly unreadable**: Prior vs Ensemble is a
  statistical tie at every σ (|Δ| ≤ 0.6, CI straddles 0). The candidate metric does
  not manufacture a winner; the ph_v0.2 ensemble lead (+0.47) does not survive
  re-metrication either — which is the truthful state of the three shipped baselines.
- **Ranking stability across repeats**: the three stored models shuffle ranks every
  repeat under every σ (known ~1-point repeat noise); the constants never enter the
  top 3 at σ ≥ 0.5.
- **Agreement with MAE**: Spearman across systems between each metric and top-1 MAE —
  micro/group-macro soft at σ ≥ 0.5: −0.9; paper-macro soft: −0.8; soft_top3 at
  σ = 0.5: −0.6; tol±0.5 top-1: −1.00 (all in the intended direction); exact top-1:
  0.00 and pairwise: +0.10 (blind to error size); MedAE: undefined — all five systems
  tie at exactly 1.0, so no rank correlation exists. Kendall τ of each metric's system
  ranking vs the candidate σ=0.5 ranking: paper-macro soft +1.0, micro/group/soft-top3
  at σ ≥ 0.5 +0.8, tol±0.5 top-1 +0.6, exact top-k +0.2, pairwise 0.0, MedAE −0.4.

**Sensitivity to grid resolution** (brief §5): shifting *every* recommendation by the
finest candidate step (+0.25) collapses exact top-1 from 0.195 → 0.000 and costs the
tolerance metric a third of its hits (0.411 → 0.267, because off-grid predictions
graze the ±0.5 cliff against 0.5-quantized labels), while soft σ=0.5 degrades
gracefully (0.377 → 0.358). Conversely a *perfect* model that prefers off-grid
half-steps scores exact top-1 = 0.00 but soft σ=0.5 = 0.882 (anchor table). If the
grid later moves to 0.25 steps, soft metrics keep working; tolerance metrics and
exact top-K break in opposite directions. This is the strongest argument for
soft-accuracy as the scored family under any future resolution change.

**Tolerance/sigma sensitivity**: hard tol±t sweeps (t ∈ {0.25, 0.5, 0.75, 1.0}) rank
constants first at t = 0.25 and models first at t ∈ {0.5, 0.75} — the same
regime boundary the σ sweep found, viewed from the hard side.

**Pairwise weight**: across the five systems the term moves candidate scores by at
most ~0.9 points (≤ 0.2 among the three models), and its coverage is 56–57% for the
models — reported per system, never hidden. Its τ = 0.0
disagreement with every other metric is *why* it should stay a small slice: it carries
an orthogonal, label-free signal (it uses only measured within-experiment preferences),
not a redundant echo of the accuracy terms. Activity retention stays an **experimental,
reported-only** metric (brief §4): it is curve-based, needs the snap-to-nearest-measured-pH
rule (no values at unmeasured pH are ever fabricated — 365/365 curves had ≥ 2 measured
points), and its "bland is safe" property (modal constant 0.676 vs models 0.606–0.609)
makes it a risk lens, not a leaderboard number.

## 5. Activity regret / retention (brief §1 + §4)

Method: for each PAZY experiment with a measured activity-vs-pH curve (primary readout,
replicate-averaged — stored in the dataset build's provenance), the model's top-1 pH is
**snapped to the nearest measured pH** (ties → lower pH) and retention =
A(p_snapped) / max(A). No interpolation, no evaluation at unmeasured pH, nothing
fabricated. Coverage: 365/365 C-series records (curves of 3–14 measured points).

| system | mean retention | median | zero-regret share |
|---|---:|---:|---:|
| PairsEnsemble | 0.609 | 0.720 | 31.3% |
| Baseline-Prior | 0.609 | 0.693 | 29.3% |
| RegKernel | 0.606 | 0.691 | 30.2% |
| constant modal | 0.676 | 0.966 | 46.6% |
| constant neutral | 0.548 | 0.595 | 15.1% |

Interpretation: activity curves are sharply peaked, so a pH that is "within tolerance"
can still forfeit most of the measurable activity. A constant 9.0 is safe (it is near
the peak of most PET curves); recommendations that venture toward a record's likely
lower-pH optimum are heavily punished when wrong. Retention is the right *reported*
lens for "what does a wrong recommendation cost in the wet lab" — and a hard one to
game, which is exactly why it should not also be the optimized number.

## 6. Backward compatibility (brief §6)

- The Temperature Benchmark v1.0 protocol, `benchmark/config.yaml`, splits, results
  and historical leaderboard are untouched. This study read only stored prediction
  arrays; nothing was retrained and no historical file was modified.
- **Temperature annex** (computed from `results/v1.0.1/models/*.json`, all 8 stored
  temperature models, no retraining): the same metric library runs unchanged with
  σ scaled to the 10 °C grid (2.5/5.0/7.5). The qualitative structure repeats — e.g.
  `openplastic_coverage_ensemble`: MAE 8.28 °C, R² +0.406, exact top-1 0.299,
  tol±5 top-1 0.473, micro soft σ=5 0.460; `baseline_plastic_only`: MAE 13.64 °C and
  **R² −0.444** (negative there too — a diagnostic, not a protocol change). A worked
  paper-clustered bootstrap on the ensemble's paper-macro soft σ=5 gives 0.437
  [0.413, 0.463] (300 papers). These numbers live only in the study artifacts; the
  temperature leaderboard is unaffected.

## 7. Recommendation (candidate `ph_v0.3`, to freeze only after approval)

1. **Score**: `0.40·micro_soft(σ=0.5) + 0.30·paper_macro_soft(σ=0.5) +
   0.20·soft_top3(σ=0.5) + 0.10·pairwise_exp_balanced`, × 100. The blend keeps the
   task's one-experiment emphasis (70% on the first pick's terms), pays papers equally
   (the two dominant papers are 45% of rows), pays the second/third recommendations
   smoothly instead of by cliff, and gives the label-free pairwise signal a bounded,
   coverage-reported 10%.
2. **σ = 0.5**, for the §2 reasons (label resolution; smallest σ without the
   constant-wins pathology; ranking-insensitivity above it; σ = 0.25 structurally
   rejected).
3. **Reported alongside, not scored**: MAE, RMSE, exact top-1/2/3 (with the
   frequency-gaming caveat), tol±0.5 top-1/2/3 (legacy comparability with ph_v0.1/0.2
   boards), group-macro soft top-1 per pH group, activity retention/regret + zero-regret
   share, pairwise coverage, R² and MedAE as diagnostics.
4. **Uncertainty**: paper-clustered bootstrap CIs on the composite, and paired
   contrasts for any "X beats Y" claim (the current three baselines are pairwise
   indistinguishable at σ ≥ 0.5 — say so on the board).
5. **Governance**: bump `protocol_version` to `ph_v0.3` and re-evaluate all
   submissions officially; pH results under ph_v0.2 stay immutable. The temperature
   task is not modified in any way.

**Limitations.** The study uses the three shipped baselines' predictions — metric
conclusions about *rankings* concern these five systems only; a genuinely better model
could reorder any of them. The bootstrap treats each paper as one cluster (repeats
ride along); paper_0259's 26.6% share means even 2000 resamples inherit its leverage
(§3 LOO numbers quantify this). Pairwise coverage is capped by the 3-recommendation
format (~57%); a system that output a full ranking over the grid would change this —
out of scope for the current task definition. Curves for retention come from digitized
PAZY readouts with replicate-averaged means; measurement error on the curve itself is
not modeled.
