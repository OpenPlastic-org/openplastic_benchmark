# LightGBM–Sequence–Polymer Ensemble (degradation)

The degradation instance of the benchmark's LightGBM sequence-polymer family, alongside
[`seqpoly_duo`](../seqpoly_duo) and [`ph_seqpoly_duo`](../ph_seqpoly_duo). It is
retrained from scratch on each fold's degradation labels.

## Contract

- `train(optimal_data, pairwise_data)` receives every endpoint once per fold. Endpoint
  identity is preserved and one endpoint-specific ensemble is fitted; raw percentages
  are never pooled across endpoints.
- `predict(model, sample, endpoint)` returns one percentage for the requested endpoint.
  The endpoint is a task selector, not a feature.
- The headline score is the **Degradation Index**:
  `0.45 × mass-loss score + 0.45 × depolymerization score + 0.10 × conversion score`,
  each endpoint score being `100 − MAE`.

## Architecture

For each endpoint:

1. Design matrix from the degradation input schema only — raw-sequence composition,
   dipeptide frequencies, the 16 shipped ESM-2 components, polymer/polymer-class
   one-hot indicators, and a smoothed leave-one-out per-polymer target encoding.
2. A small LightGBM L1 shape grid is scored on a paper-level holdout **inside the
   training fold**; the winning shape is frozen.
3. The final model averages three seeds fitted on all endpoint training rows.

## Run

```bash
.venv/bin/python scripts/evaluate_unified_degradation.py \
  --model biodegradation_seqpoly_duo --no-track
```

Results are written to
`results/biodegradation/v0.2.0/models/biodegradation_seqpoly_duo.json`.
