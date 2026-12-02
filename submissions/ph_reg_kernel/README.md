# pH-RegKernel

Optimal-pH port of the temperature benchmark's `openplastic_reg_kernel` (the model the
OpenPlastic website serves). The architecture and hyperparameters are reused; **no
temperature regression weight is transferred** — the LightGBM L1 regressor is retrained
from scratch on each fold's pH labels, and the residual kernel that spreads the point
prediction over the grid is re-measured in pH units on held-back training papers
(30 % of papers, never individual rows).

- Point prediction → probability over the pH grid 3–11 (kernel width 0.5 pH = the
  tolerance, mirroring the temperature port's kernel = half the grid step)
- Top-3 grid values by probability are the recommendations
- `score_ph` returns the spread probability at the nearest candidate (pairwise
  diagnostic only)
- Handles the pH dataset's sparse features natively: PAZY rows carry only the
  conditions their source provides; missing values stay missing (NaN), never zero
