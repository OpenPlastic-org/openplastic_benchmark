# pH-SeqPoly-Duo

Enzyme-sequence + polymer optimal-pH model (ph_v0.5 continuous contract): the
temperature twin of this architecture is `submissions/seqpoly_duo`; same selection
protocol, task-specific constants and readout.

## Architecture

Three probability components over a fine kernel grid, blended; `predict` returns the
blend's **expected value** — one continuous, unrounded pH (the grid lives only inside
the kernel smoothing, never in the protocol):

1. **REG** — a seed-bagged LightGBM L1 point regressor over the schema features
   (which include the 21 shipped ESM-2 mean-pooled principal components) **plus an
   engineered sequence × polymer block**:
   - 23 composition descriptors computed from the raw `enzyme_sequence` (per-residue
     fractions, charged/aromatic class summaries, Kyte-Doolittle hydropathy, a pH-7
     net-charge proxy) — no ids or weights needed, so unlike the ESM join they also
     cover the PAZY rows that carry no `enzyme_id`;
   - per-polymer centred ESM PCs (`sp_pcres_*`) — how atypical the enzyme's sequence
     is *for its polymer*, with polymer centres learned on training rows (rare or
     unseen polymers fall back to the global centre);
   - a shrunk per-polymer target encoding (`sp_poly_te`).
   The point is spread over the grid with the regressor's own residuals, measured on
   held-back **training papers**.
2. **PRIOR** — a per-polymer kernel-smoothed label distribution, shrunk toward the
   global distribution for rare polymers (the pure polymer signal).
3. **PAIRS** — a LightGBM utility u(features, ph) trained on the benchmark's 21,443
   within-setting pH comparisons (both orderings, `comparison_weight` as sample weight
   so one experiment/setting keeps one vote), evaluated at every grid point.

## Autonomous selection — training-only validation

Inside `train()`, on the fold's training rows:

- **Configuration**: 6 candidates (regressor shape × with/without the engineered
  block) are scored on a 25% **paper-level** holdback by the MAE of the seed-averaged
  point prediction — an honest training-side proxy, because the official
  activity-retention score is computed by the evaluator from measured curves the
  model never sees.
- **Blend weights**: a fixed candidate list is scored on the same holdback by the MAE
  of the blended expectation, with the components trained on the remaining 75% of
  papers.
- **Residual calibration**: a further 30% paper holdback measures the regressor's
  residuals; the final regressor is refitted on all training rows.

The winning configuration and weights are frozen into the model. Deterministic seeds;
fixed candidate order; ties broken by that order. On tiny/synthetic folds selection
is skipped and safe defaults are used.

## Leakage discipline

All encoders (category levels, polymer target encoding, polymer PC centres, prior,
residuals) are fitted only on rows `train()` received; inner holdbacks are by whole
papers, never rows; `predict` reads nothing beyond the sample; pairwise rows
contribute only orderings and comparison weights. The measured activity curves used
for scoring are evaluator-side provenance and are never read (prediction samples
strip them, and this model does not touch `provenance` even in training rows).
