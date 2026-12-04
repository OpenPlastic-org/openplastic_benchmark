# pH-EnzymeOnly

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

pH: regression predicts one continuous value, clipped only to the valid [0,14]
range. Each training paper receives equal total sample weight; the fallback is
the paper-balanced training mean. The official evaluator, not the model, measures
activity retention. Training uses optimal-pH labels, not held-out activity curves.

Evaluation uses the unchanged official paper-level splits (3 repeats × 5 folds).
This is not a sequence-disjoint benchmark: homologous or identical proteins can
occur across papers. Supplied embedding PCA components were computed upstream;
this submission reuses those published features and fits no global transform.
Records lacking sequence information are still evaluated through the prior.

## Full official evaluation

Completed all 15 evaluations (3 repeats × 5 folds), with 1,983 predictions per repeat.
Dataset v0.2.0, protocol ph_v0.5, results v0.4.0: OpenPlastic Score **73.5580**, MAE **0.831 pH**, RMSE **1.117 pH**. The score uses 1,514 scoreable records over 95 papers per repeat; diagnostics include all 1,983 records.

Result and out-of-fold predictions: [`ph_enzyme_only.json`](../../results/ph/v0.4.0/models/ph_enzyme_only.json).
The leaderboard records the verified full-protocol evaluation results.
