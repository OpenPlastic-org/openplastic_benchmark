# OpenPlastic-CoverageEnsemble-v2

Second generation of the coverage ensemble (`openplastic_coverage_ensemble`, official score 59.51 on dataset v1.0.1). The scoring semantics, greedy coverage recommendation, paper-disjoint inner validation and forward mixture selection are unchanged and asserted by `tests/test_coverage_model_v2.py`.

## What changed from v1

- **Shared dense design matrix.** All kinds are trained on one encoding per fold: one-hot categorical identity (enzyme/polymer/organism), median-imputed numerics with missing-value indicators. The encoder is fitted on training rows only and uses no outcome information; unseen categories are ignored at predict time.
- **Larger candidate pool.** Adds a candidate-cover kind (one classifier row per record x grid candidate, mapped back to outcome masks geometrically) and a pairs-augmented kind (win-count pseudo-optima from the training comparisons as low-confidence extra labels). Five-step forward selection on inner out-of-paper predictions decides per fold whether they earn mixture weight; inner validation can assign them zero.
- **Per-record feature cache.** Features are a pure function of the record and are now extracted once per record per process instead of several times per fit, roughly halving train time.

## What was tried and rejected (leakage-free inner validation, `src/research/experiments/`)

All comparisons use paper-grouped inner CV inside each outer fold's training partition; the inner utility equals the official score semantics (unit-tested).

- **Pure pairwise tournament** on the 12,418 comparisons: inner 24.6, far below label models.
- **PAZy supplementary assays** as a family-level temperature prior (28.6) or as curve features (identical to baseline: only 41 of 387 papers overlap, features nearly constant). Used only when a PAZy record's DOI belongs to a training paper of the current fold.
- **kNN in ESM-2 component space**, standalone (49.6) or as tree features (53.4): the gradient-boosted kinds already extract what the 21 components offer.
- **Pseudo-labels from comparison win-counts** (53.6 on the 3-fold check): no improvement over the same classifier on labels alone.

The ordinal component keeps its weak midpoint supervision from training comparisons (weight 0.35, normalized per experiment); the `ordinal_nopair` ablation showed the gain from pairs is small but the ablation direction is consistent.

## Data handling

Features are the provided assay features, categorical enzyme/polymer/organism identity and sequence amino-acid composition. Missing numerical values stay missing for LightGBM and are median-imputed (training rows only) for the shared matrix. No paper ID, DOI, publication year, experiment ID, target or label source is used as an input feature; paper IDs only define inner validation partitions and experiment IDs only normalize pair weights. No PAZy assays, external data or pretrained weights are loaded. No dataset or result files are opened by `model.py`. Seed 1729; two threads per estimator.

Run:

```bash
python scripts/validate_submission.py --model src/models/openplastic_coverage_ensemble_v2
python -m benchmark.evaluate --model src/models/openplastic_coverage_ensemble_v2 --dataset-version v1.0.1
```

Official performance comes only from the full 15 outer evaluations; inner selection scores are not leaderboard scores.
