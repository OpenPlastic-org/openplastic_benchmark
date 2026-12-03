# pH-Baseline-Prior

The optimal-pH task's reference baseline. Uses **only the polymer**: for each polymer,
the MEDIAN of the training `best_ph` labels for that polymer — returned as one
continuous, unrounded value under the ph_v0.5 regression contract — falling back to
the global median below eight training labels.

No features, no sequences, no pairwise data. It exists to be the bar: a pH model that
cannot beat it has learned nothing from the enzyme, the sequence or the assay
conditions. Copy this directory to start your own submission.

- Task protocol: `benchmark/ph_config.yaml` (ph_v0.5: one continuous pH value, no grid)
- Temperature analogue: `submissions/baseline_plastic_only/`
