# pH-EnzymeOnly-MLP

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

pH uses unchanged protocol ph_v0.5, dataset v0.2.0, results v0.4.0. Returns
one continuous regression prediction clipped to [0,14], without rounding.
The official evaluator computes paper-balanced measured-activity retention;
training optimizes squared pH error, not the held-out activity curves.

All 3 repeats × 5 paper-held-out folds are evaluated. The benchmark is not
sequence-disjoint: identical/homologous enzymes can appear in different papers.
The published ESM-2 PCA features were computed upstream; no new global transform
is fitted. The earlier Extra Trees submissions remain separate, unchanged entries.

## Full official evaluation

Completed all **15 evaluations**, with **1,983** unique
predictions in each of three repeats. OpenPlastic Score: **71.8310**.
Paper-macro measured-activity retention: **71.831%**;
MAE **0.919 pH**, RMSE **1.172 pH**.

[Verified result and all out-of-fold predictions](../../results/ph/v0.4.0/models/ph_enzyme_only_mlp.json).
Evaluated locally with Python 3.9.6, NumPy 2.0.2 and scikit-learn 1.6.1.
Scores are recorded individually in the task leaderboard.

Reproduce from the repository root:

```sh
.venv/bin/python -m benchmark.ph_evaluate --model submissions/ph_enzyme_only_mlp
```
