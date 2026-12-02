"""pH-Baseline-Prior — the optimal-pH reference baseline, and the starting point.

    cp -r submissions/ph_baseline_prior submissions/my_ph_model

This is the pH task's analogue of the temperature benchmark's Baseline-PlasticOnly: it
uses nothing but the polymer, so it is the bar a pH model has to clear. If yours cannot
beat it, it has learned nothing from the enzyme, the sequence or the assay conditions.

How it works
------------
For each polymer, look at the best pH values reported for that polymer in the CURRENT
TRAINING FOLD, and pick the three grid points that cover the most of them.

The greedy part matters. The three *individually* most common grid points tend to be
neighbours, and with a 0.5 pH tolerance on a 0.5-step grid (ph_v0.4) a recommendation
covers exactly the labels at its own grid point (a label at 8.5 is covered only by 8.5).
Choosing each recommendation by how many *still-uncovered* labels it adds therefore
picks genuinely distinct masses of labels; the mechanism is unchanged from the 1.0-step
grid, it just works harder now.

Polymers with fewer than MIN_PER_POLYMER training labels fall back to the global order.
In the pH dataset most PAZY optima are PET, so the fallback does real work.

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
from typing import Any

# Must match benchmark/ph_config.yaml. Returning anything off this grid is rejected.
GRID = [3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5,
        10.0, 10.5, 11.0]
TOLERANCE = 0.5          # a recommendation counts as correct within this many pH units
N = 3                    # exactly three, distinct, best first
MIN_PER_POLYMER = 8      # below this, a polymer-specific order is not trustworthy


def _greedy_cover(targets: list[float], n: int = N) -> list[float]:
    """Pick n grid points covering as many targets as possible, best first."""
    remaining = list(targets)
    chosen: list[float] = []
    for _ in range(n):
        best, best_hits = None, -1
        for g in GRID:
            if g in chosen:
                continue
            hits = sum(1 for t in remaining if abs(t - g) <= TOLERANCE)
            if hits > best_hits:
                best, best_hits = g, hits
        if best is None:
            break
        chosen.append(best)
        remaining = [t for t in remaining if abs(t - best) > TOLERANCE]
    for g in GRID:                       # pad if the training data was degenerate
        if len(chosen) == n:
            break
        if g not in chosen:
            chosen.append(g)
    return chosen[:n]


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
        "orders": {p: _greedy_cover(v) for p, v in by_polymer.items()
                   if len(v) >= MIN_PER_POLYMER},
        "counts": {p: len(v) for p, v in by_polymer.items()},
        "fallback": _greedy_cover(everything),
    }


def predict(model: dict[str, Any], sample: dict[str, Any]) -> list[float]:
    """Return exactly three distinct grid pH values, best first.

    `sample` carries polymer, enzyme_id, enzyme_sequence, organism and features. It does
    NOT carry the target, the paper id, or the pH values the author tested.
    """
    polymer = sample.get("polymer")
    order = model["orders"].get(str(polymer)) if polymer else None
    return list(order if order else model["fallback"])


# Optional. Implementing it adds a pairwise-accuracy column to your result, which is a
# diagnostic only - it does not affect the OpenPlastic Score. This baseline has no
# notion of a per-pH score, so it does not implement it.
#
# def score_ph(model, sample, ph):
#     """Relative degradation score at this pH - higher means better."""
#     raise NotImplementedError
