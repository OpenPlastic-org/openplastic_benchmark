# Ridge Regression

Canonical linear baseline for the temperature, optimal-pH and degradation tasks.

The model is deliberately one architecture across all three tasks: an L2-regularised
linear regressor with fixed `alpha=10` and the SVD solver. Everything that is fitted
(medians, category levels, scaler, target scale) is fitted inside `train` on the
current fold only.

## Inputs

The model reads the schema-governed `features` block when the task supplies one, and
adds deterministic, label-free sequence descriptors:

- log sequence length and the 20 canonical amino-acid fractions;
- 64 hashed dipeptide fractions;
- the 16 shipped ESM-2 components when present;
- polymer and polymer class as categorical fields;
- all other model-facing numeric and categorical features, including recovered
  conditions where the task's schema exposes them.

Missing numeric values are median-imputed with an explicit missingness indicator;
missing categories get their own level. Nothing is zero-filled, and identifiers,
labels and provenance never enter the feature matrix.

## Task outputs

| Task | Fit | Prediction |
| --- | --- | --- |
| Temperature | one scalar regressor | the three distinct 20-90 °C grid points nearest the scalar, ties to the lower value |
| Optimal pH | one scalar regressor | one continuous pH value clipped to [0, 14] |
| Degradation | one regressor per endpoint | one percentage in [0, 100] for the endpoint selected by the evaluator |

Degradation keeps mass loss, depolymerization and conversion separate; endpoint
identity is a task selector and is never a feature.

## Why it is in the three-model roster

It is the linear counterpart to the LightGBM model: same split, same scoring protocol,
same model-facing inputs, but no tree interactions. Comparing the two isolates how much
of the signal needs nonlinearity, and comparing either with Enzyme Prior isolates how
much comes from enzyme identity alone.

## Reproduce

```sh
.venv/bin/python scripts/evaluate_unified.py --model ridge_regression
.venv/bin/python scripts/evaluate_unified_ph.py --model ridge_regression
.venv/bin/python scripts/evaluate_unified_degradation.py --model ridge_regression
```
