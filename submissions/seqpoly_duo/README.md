# SeqPoly-Duo (temperature)

Enzyme-sequence + polymer temperature model: the sequence block and the polymer block
are fused explicitly, and every architecture choice is made by paper-level validation
on training data only.

## Architecture

Three probability components over the frozen 8-point grid, blended and read out as the
top-3 candidates:

1. **REG** — a seed-bagged LightGBM L1 point regressor over the schema features
   (which include the 21 shipped ESM-2 mean-pooled principal components) **plus an
   engineered sequence × polymer block**:
   - 23 composition descriptors computed from the raw `enzyme_sequence` (per-residue
     fractions, charged/aromatic class summaries, Kyte-Doolittle hydropathy, a pH-7
     net-charge proxy) — no ids or weights needed, so they cover every row;
   - per-polymer centred ESM PCs (`sp_pcres_*`) — how atypical the enzyme's sequence
     is *for its polymer*, with polymer centres learned on training rows (rare or
     unseen polymers fall back to the global centre);
   - a shrunk per-polymer target encoding (`sp_poly_te`) and its support count.
   The point is spread over the grid with the regressor's own residuals, measured on
   held-back **training papers**.
2. **PRIOR** — a per-polymer kernel-smoothed label distribution, shrunk toward the
   global distribution for rare polymers (the pure polymer signal).
3. **COVERAGE** — the baseline's greedy per-polymer cover, read as a soft distribution:
   the three grid points covering the most of that polymer's training labels (best
   pick first), shrunk toward the global cover for rare polymers.
4. **PAIRS** — a LightGBM utility u(features, t) trained on the benchmark's
   within-setting temperature comparisons (both orderings, `comparison_weight` as
   sample weight so one setting keeps one vote), evaluated at every grid point.

## Autonomous selection — training-only validation

Inside `train()`, on the fold's training rows:

- **Configuration**: 6 candidates (regressor shape × with/without the engineered
  block) are scored on a 25% **paper-level** holdback by the *official* top-3 score
  (the frozen 0.6 micro + 0.4 macro protocol blend, replicated from
  `benchmark/config.yaml`).
- **Blend weights**: a fixed candidate list — with and without the coverage
  component — is scored on the same holdback with the components trained on the
  remaining 75% of papers.
- **Residual calibration**: a further 30% paper holdback measures the regressor's
  residuals; the final regressor is refitted on all training rows.

The winning configuration and weights are frozen into the model. Deterministic seeds;
fixed candidate order; ties broken by that order. On tiny/synthetic folds selection
is skipped and safe defaults are used.

## Leakage discipline

All encoders (category levels, polymer target encoding, polymer PC centres, prior,
residuals) are fitted only on rows `train()` received; inner holdbacks are by whole
papers, never rows; `predict` reads nothing beyond the sample; pairwise rows
contribute only orderings and comparison weights. No provenance field is read.

## Files

- `model.py` — the model (temperature instance; the pH twin is
  `submissions/ph_seqpoly_duo`).
- `requirements.txt` — `lightgbm`, `numpy`.
