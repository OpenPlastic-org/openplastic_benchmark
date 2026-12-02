# pH-Baseline-Prior

The optimal-pH task's reference baseline. Uses **only the polymer**: for each polymer,
the three grid points (pH 3–11, integer steps) that greedily cover the most training
`best_ph` labels for that polymer, falling back to the global order below eight
training labels.

No features, no sequences, no pairwise data. It exists to be the bar: a pH model that
cannot beat it has learned nothing from the enzyme, the sequence or the assay
conditions. Copy this directory to start your own submission.

- Task protocol: `research/ph_benchmark/PHASE3_PROTOCOL.md`
- Grid pH 3–11 step 1.0; a recommendation counts within ±0.5 pH
- Temperature analogue: `submissions/baseline_plastic_only/`
