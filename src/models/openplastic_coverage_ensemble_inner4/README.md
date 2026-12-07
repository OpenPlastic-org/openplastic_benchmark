# OpenPlastic-CoverageEnsemble-Inner4 (config B)

Coverage ensemble for dataset v1.0.1 (protocol v1.0). It extends the previous
generation. **This variant changes one hyperparameter of the champion
OpenPlastic-CoverageEnsemble-v1.0.1: the paper-grouped inner cross-validation used
for policy selection runs with 4 folds instead of 3** (`GroupKFold(n_splits=4)` in
`train()`). Each inner candidate is then trained on 75% of the training papers —
closer to the deployed full-data fit — and the mixture-weight optimization pools 4
out-of-fold blocks instead of 3, reducing selection variance. Candidate pool,
features, policy stages (greedy forward + continuous weight ascent), scoring
semantics and seed 1729 are unchanged. Leakage-free inner-CV harness estimate:
60.93 vs 60.43 for the 3-fold policy (src/research/pazy_integration/, config-B arm).
coverage-ensemble generation (official 60.29 on this dataset; published champion
`openplastic_reg_kernel` 58.04). Scoring semantics, greedy coverage recommendation,
paper-disjoint inner validation and the label-blind feature set are unchanged and
asserted by `tests/test_coverage_model_v1_0_1.py`.

## What it adds over the previous generation

- **Candidate pool.** Adds `know_ord_tail` — the ordinal survival-curve kind trained on knowledge-augmented features (curated thermophile/psychrophile genus/phylum classes, thermophile species epithets, aliphatic index and compositional thermostability proxies) with stronger temperature-tail up-weighting — and a quantile-regression distribution kind. All knowledge features are computable from the prediction sample before any experiment.
- **Policy layer inside `train()`.** Mixture weights are no longer restricted to the greedy equal-weight forward selection: after greedy selection, coordinate ascent tunes continuous mixture weights against the official utility on paper-disjoint inner out-of-fold predictions. Inner simulation: greedy 59.94 → +weights **60.39–60.43** (previous-generation sim: 59.64 → official 60.29).

## What was tried and rejected (leakage-free inner validation, 15 outer folds)

- Knowledge features without tail re-weighting: identical to the plain kinds (the trees already extract `thermo_lineage`, genus and amino-acid composition).
- Distribution sharpening (fixed α or α selected on inner OOF): neutral to harmful; α=1 chosen in 7/15 folds and the pooled mean dropped.
- Per-macro-group mixture overrides: +3.6 points when routed by the *true* group — but the true group is unavailable at prediction time. Routed by the predicted group they **lose 2.3 points** (router noise misroutes rows). The shipped model therefore uses a single global mixture.
- Quantile-regression distributions (54.0), seed bagging (53.7), DART boosting (54.1), feature-fraction 0.5: all below the plain kinds as singles; kept only `quant` in the pool as greedy/ascent diversification.
- Polymer-family win-temperature priors from the 12,418 comparisons blended at β 0.15: neutral (−0.4 to 0). This closes the pairwise-comparisons avenue: midpoint supervision (+0.04), win-count pseudo-labels (0), a dedicated tournament (−33) and family priors (−0.4) all fail to add signal.

## Data handling

Features are the provided assay features, categorical enzyme/polymer/organism identity and sequence composition, plus the declared curated biology table. No paper ID, DOI, publication year, experiment ID, target or label source is used as an input feature. No PAZy assays, no kNN-ESM similarity features, no pretrained weights beyond the benchmark's ESM-2 components. No dataset or result files are opened by `model.py`. Seed 1729; two threads per estimator.

Run:

```bash
python scripts/validate_submission.py --model src/models/openplastic_coverage_ensemble_v1_0_1
python -m benchmark.evaluate --model src/models/openplastic_coverage_ensemble_v1_0_1 --dataset-version v1.0.1
```

Official performance comes only from the full 15 outer evaluations; inner selection scores are not leaderboard scores.
