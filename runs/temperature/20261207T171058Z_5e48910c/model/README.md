# identity_polymer_baseline (temperature)

Fitted tables for the identity/sequence + polymer baseline.

- `final_model.json.gz` - fit on every label of this task, for local inference
  (`scripts/predict.py`); it is not used for any reported metric.
- `fold_models.json.gz` - one fitted model per shared split fold, keyed
  `r<repeat>f<fold>`; these produced `predictions.parquet`.
- `baseline_models.py` - exact inference code snapshot.
- `manifest.json` - sha256 of every artifact.
