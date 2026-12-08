# LightGBM–Residual Kernel (degradation)

The degradation counterpart of [`openplastic_reg_kernel`](../openplastic_reg_kernel)
and [`ph_reg_kernel`](../ph_reg_kernel). The architecture is the same transparent
LightGBM L1 (conditional-median) point regressor; it is retrained from scratch on each
fold's degradation labels under the new endpoint-aware contract.

- `train(optimal_data, pairwise_data)` is called **once per fold** with all three
  endpoints. The model preserves endpoint identity and fits one regressor per endpoint.
- `predict(model, sample, endpoint)` returns one percentage for the endpoint the
  evaluator asks about. The endpoint is a task selector, not an input feature.
- The headline score is the **Degradation Index**:
  `0.45 × mass-loss score + 0.45 × depolymerization score + 0.10 × conversion score`,
  where each endpoint score is `100 − MAE`. Raw percentage labels are never pooled.
- Inputs are composition/dipeptide descriptors from the raw sequence, the 16 shipped
  ESM-2 components, polymer identity and polymer class. Missing embeddings stay NaN.

## Run

```bash
.venv/bin/python scripts/evaluate_unified_degradation.py \
  --model biodegradation_reg_kernel --no-track
```

Full metrics, endpoint details and out-of-fold predictions are written to
`results/biodegradation/v0.2.0/models/biodegradation_reg_kernel.json`.
