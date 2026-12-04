# EnzymeOnly

Enzyme-only model derived from the task's reference baseline interface. Inputs are
protein sequence length (log1p), the 20 amino-acid fractions, and the 21 supplied
ESM-2 components (`esm_pc0..15`, `esm_dpc0..3`, `esm_delta_norm`). This explicit
allowlist excludes polymer, organism, enzyme identifiers, all assay conditions,
measured/predicted melting temperatures, provenance and outcome-derived fields.
No files or external services are read by the model. Embeddings are reused inline;
no additional pretrained model or dataset is downloaded.

All fitting takes place in `train` on the supplied fold: entirely missing columns
are dropped, other missing values receive training-column medians with missingness
indicators. Missing values are never interpreted as measured zero. With no usable
sequence features, prediction uses a training-fold prior. Noncanonical residues
are ignored when computing composition. Empty training sets are supported.

The fixed, untuned Extra Trees ensemble has 160 trees, minimum leaf size 3,
feature fraction 0.8, seed 2026, and one worker. No outer-fold score is used to
select hyperparameters. Pairwise data are unused, never treated as optima.

Temperature: classification over training-label values estimates a conditional
label distribution. The reference baseline's greedy coverage selects exactly three
distinct grid temperatures, maximizing remaining probability within 5 C each time.
Training records receive equal weight; the fallback is their empirical distribution.

Evaluation uses the unchanged official paper-level splits (3 repeats × 5 folds).
This is not a sequence-disjoint benchmark: homologous or identical proteins can
occur across papers. Supplied embedding PCA components were computed upstream;
this submission reuses those published features and fits no global transform.
Records lacking sequence information are still evaluated through the prior.

## Full official evaluation

Completed all 15 evaluations (3 repeats × 5 folds), with 903 predictions per repeat.
Dataset v1.0.1, protocol v1.0: OpenPlastic Score **54.2687**, top-1 **44.52%**, top-3 **76.78%**, top-1 MAE **9.728 °C**.

Result and out-of-fold predictions: [`enzyme_only.json`](../../results/v1.0.1/models/enzyme_only.json).
The leaderboard records the verified full-protocol evaluation results.
