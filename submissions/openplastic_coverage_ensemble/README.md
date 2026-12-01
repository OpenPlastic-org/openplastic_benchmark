# OpenPlastic-CoverageEnsemble

Models the probability of each distinguishable success pattern on the temperature grid, including the two valid recommendations for a label on a 5-degree boundary. Greedy selection maximizes additional coverage instead of spending multiple recommendations on the same probability mass.

Three paper-disjoint inner folds select among LightGBM classifiers, ExtraTrees, random forests, LightGBM regression densities and an ordinal model using training-only temperature comparisons. A five-step forward ensemble chooses architecture, bandwidth and mixture using only inner out-of-paper predictions. Final estimators refit on the supplied outer training records. The micro/macro mixture weights are computed from each training partition. The scored data, protocol, splits, labels and evaluator are unchanged.

The ordinal component treats higher-temperature wins as weak evidence that an optimum exceeds the midpoint. This is a modelling assumption, not a new optimum label; comparisons are normalized per experiment and receive lower weight than direct labels. Inner validation can assign it zero weight.

Features are the provided assay features, categorical enzyme/polymer/organism identity and sequence amino-acid composition. Missing numerical values remain missing for LightGBM and are imputed from training only for sklearn trees. Unseen categorical levels are handled by the respective encoders. No paper ID, DOI, publication year, experiment ID, target or label source is used as an input feature. Paper IDs only define inner validation partitions and experiment IDs only normalize pair weights.

No PAZY supplementary assays or external datasets are used. Precomputed ESM-2 features are inherited from the benchmark and declared in metadata. No dataset or result files are opened by model.py. Seed 1729; two threads per estimator.

Run:

```bash
python tools/validate_submission.py --model submissions/openplastic_coverage_ensemble
python -m benchmark.evaluate --model submissions/openplastic_coverage_ensemble --dataset-version v1.0.1
```

A score of 70 is a development target, not a promised result. Official performance must come from the full 15 outer evaluations; inner selection scores are not leaderboard scores.
