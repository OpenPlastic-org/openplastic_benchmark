"""pH-Baseline-Prior — the optimal-pH reference baseline, and the starting point.

    cp -r submissions/ph_baseline_prior submissions/my_ph_model

This is the pH task's analogue of the temperature benchmark's Baseline-PlasticOnly: it
uses nothing but the polymer, so it is the bar a pH model has to clear. If yours cannot
beat it, it has learned nothing from the enzyme, the sequence or the assay conditions.

How it works (ph_v0.5 continuous contract)
------------------------------------------
For each polymer, look at the best pH values reported for that polymer in the CURRENT
TRAINING FOLD and return their MEDIAN — one continuous, unrounded value, evaluated
exactly as returned. Under ph_v0.4 this baseline returned the three grid points
covering the most labels; the single continuous centre of the same evidence is the
median, so the model's identity is unchanged ("what does this polymer usually like?")
while its output becomes what the regression protocol scores.

Polymers with fewer than MIN_PER_POLYMER training labels fall back to the global
median. In the pH dataset most PAZY optima are PET, so the fallback does real work.

Where to start when adapting it
-------------------------------
* `train()` gets both pH datasets for this fold, labels included. The pairwise data is
  ignored here; 21,443 within-setting comparisons sit unused.
* `predict()` only reads `sample["polymer"]`. Everything else is available and unused:
  `features` (29, including ESM-2 components and Tm for PlasticDB rows),
  `enzyme_sequence`, `enzyme_id`, `organism`.
* Fit everything inside `train()`. If you need validation data, hold back whole papers
  from what you were given — `paper_id` is on every training record for exactly that.
"""
from __future__ import annotations

from collections import defaultdict
from statistics import median
from typing import Any

MIN_PER_POLYMER = 8      # below this, a polymer-specific centre is not trustworthy
DEFAULT_PH = 7.0         # only for a degenerate fold with no labels at all


def train(optimal_data: list[dict[str, Any]],
          pairwise_data: list[dict[str, Any]]) -> dict[str, Any]:
    """Fit on this fold's training records and return whatever predict() needs.

    optimal_data : records with "best_ph" (the target), "polymer", "features"
    pairwise_data: records with "ph_1", "ph_2" and "preferred" (1 or 2) - a comparison,
                   not an optimum. Unused by this baseline.
    """
    by_polymer: dict[str, list[float]] = defaultdict(list)
    everything: list[float] = []
    for r in optimal_data:
        ph = r.get("best_ph")
        if ph is None:
            continue
        everything.append(float(ph))
        if r.get("polymer"):
            by_polymer[str(r["polymer"])].append(float(ph))

    return {
        "medians": {p: float(median(v)) for p, v in by_polymer.items()
                    if len(v) >= MIN_PER_POLYMER},
        "counts": {p: len(v) for p, v in by_polymer.items()},
        "global_median": float(median(everything)) if everything else None,
    }


def predict(model: dict[str, Any], sample: dict[str, Any]) -> float:
    """Return one continuous optimal-pH value (no rounding, no grid).

    `sample` carries polymer, enzyme_id, enzyme_sequence, organism and features. It does
    NOT carry the target, the paper id, or the pH values the author tested.
    """
    polymer = sample.get("polymer")
    med = model["medians"].get(str(polymer)) if polymer else None
    if med is None:
        med = model["global_median"]
    if med is None:
        med = DEFAULT_PH
    return float(med)
