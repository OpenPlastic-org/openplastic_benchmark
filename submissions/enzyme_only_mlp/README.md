# EnzymeOnly-MLP

MLP regression: hidden layers (32,16), ReLU, Adam, alpha=1, batch size up to 64, learning rate 0.001, maximum 1000 epochs, tolerance 1e-4, 30 epochs without training-loss improvement, seed 2026. Random record-level validation / early_stopping is disabled.

Uses the previous enzyme-only submission's explicit feature allowlist: log1p sequence
length, 20 canonical amino-acid fractions, and the 21 inline supplied ESM-2 components
(`esm_pc0..15`, `esm_dpc0..3`, `esm_delta_norm`). No polymer, organism, enzyme ID,
assay conditions, melting temperatures, provenance or outcomes enter the features.
Noncanonical residues are excluded from length/composition. No data files, network
services or pretrained weights are loaded. Existing ESM-2 features are reused;
no additional models or data are downloaded.

Each call to `train` fits column selection (drops wholly absent columns), median
imputation with missingness indicators, input standardization and target
standardization solely on that fold's supplied optimal-label training records.
Missing values are not interpreted as zero. Records have equal training weight.
Pairwise records are unused because comparisons are not optima. With no usable
sequence features, predictions fall back to the training-label mean. Empty-fold
fallback: 50 C / pH 7. Hyperparameters are fixed in advance, not selected on outer
test folds. Numerical training uses one thread.

Temperature uses the unchanged v1.0 protocol on dataset v1.0.1. Each scalar
prediction is decoded into the three nearest distinct grid temperatures (20..90 C
in steps of 10), ordered by distance; ties prefer the lower value. This common
fixed decoder makes the three regression architectures directly comparable.

All 3 repeats × 5 paper-held-out folds are evaluated. The benchmark is not
sequence-disjoint: identical/homologous enzymes can appear in different papers.
The published ESM-2 PCA features were computed upstream; no new global transform
is fitted. The earlier Extra Trees submissions remain separate, unchanged entries.

## Full official evaluation

Completed all **15 evaluations**, with **903** unique
predictions in each of three repeats. OpenPlastic Score: **54.1120**.
Top-1 accuracy **42.562%**, top-3 accuracy **80.509%**,
top-1 MAE **9.350 C**.

[Verified result and all out-of-fold predictions](../../results/v1.0.1/models/enzyme_only_mlp.json).
Evaluated locally with Python 3.9.6, NumPy 2.0.2 and scikit-learn 1.6.1.
Scores are recorded individually in the task leaderboard.

Reproduce from the repository root:

```sh
.venv/bin/python -m benchmark.evaluate --model submissions/enzyme_only_mlp
```
