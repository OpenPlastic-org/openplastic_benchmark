# pH-PairsEnsemble

The third pH baseline and the only one that trains on the pH task's **pairwise file** —
21,443 within-setting "pH a beat pH b" comparisons — PAZY activity–pH sweeps (every
eligible readout, one experiment = one vote) plus PlasticDB condition-matched pH series
(the temperature benchmark's pairwise file never helped; here it is a first-class
training signal).

Three probability components (the grid below is each component's internal smoothing
device, never a protocol restriction), blended:

1. **Prior** — kernel-smoothed per-polymer label distribution, shrunk toward the global
   distribution for rare polymers.
2. **Reg** — LightGBM L1 point regressor + residual spread over the grid (the
   `ph_reg_kernel` design, retrained from scratch on pH labels; no temperature weights).
3. **Pairs** — LightGBM binary classifier u(features, ph) trained on both orderings of
   every comparison, with `comparison_weight` as sample weight so one experiment cannot
   dominate; evaluated at each grid point to give a per-candidate utility.

**The blend weights are learned, not hand-picked:** 25 % of training papers are held
back (whole papers only), components are trained on the rest, and the weight triple from
a fixed candidate list that maximises top-3 coverage on the held-back papers wins.
Components are then retrained on all training data. Deterministic (fixed seeds, fixed
candidate order, ties broken by order). This weight-selection criterion is unchanged
from ph_v0.4; only the readout changed.

**ph_v0.5 readout:** `predict` returns the blended distribution's expected value,
`sum_g p_g * g` over the model's internal kernel grid — one continuous, unrounded pH
value evaluated exactly as returned (the grid is this model's smoothing device, never
a protocol restriction).
