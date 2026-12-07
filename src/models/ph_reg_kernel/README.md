# pH-RegKernel

Optimal-pH port of the temperature benchmark's `openplastic_reg_kernel` (the model the
OpenPlastic website serves). The architecture and hyperparameters are reused; **no
temperature regression weight is transferred** — the LightGBM L1 (conditional-median)
regressor is retrained from scratch on each fold's pH labels.

- The point prediction is returned directly: one continuous, unrounded pH value under
  the ph_v0.5 continuous contract (the ph_v0.4 residual-spread-over-grid machinery
  existed only to rank three recommendations and is gone; the trained regressor is
  unchanged — same objective, features and seed, fit on all training rows)
- Handles the pH dataset's sparse features natively: PAZY rows carry only the
  conditions their source provides; missing values stay missing (NaN), never zero
