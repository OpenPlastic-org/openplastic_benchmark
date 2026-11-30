"""Baseline-PlasticOnly — the reference baseline, and the starting point to copy.

    cp -r submissions/baseline_plastic_only submissions/my_model

This is a complete, working submission that scores a real 41.62 on the leaderboard. It
uses nothing but the polymer, which makes it the bar a model has to clear: if yours
cannot beat it, it has learned nothing from the enzyme or the assay conditions.

How it works
------------
For each polymer, look at the best temperatures reported for that polymer in the
CURRENT TRAINING FOLD, and pick the three grid points that cover the most of them.

The greedy part matters. The three *individually* most common grid points tend to be
neighbours, and with a 5 C tolerance on a 10 C grid they largely cover the same labels.
Choosing each recommendation by how many *still-uncovered* labels it adds gives three
spread-out suggestions, which is the point of being allowed three experiments.

Polymers with fewer than MIN_PER_POLYMER training labels fall back to the global order,
because a greedy choice over a handful of labels is noise. In v1.0 most polymers are
rare — 65% of records are PET — so the fallback does real work.

Where to start when adapting it
-------------------------------
* `train()` gets both datasets for this fold, labels included. The pairwise data is
  ignored here; 12,427 comparisons sit unused, and nothing so far has turned that
  volume into a clear gain.
* `predict()` only reads `sample["polymer"]`. Everything else is available and unused:
  `features` (42 of them, including ESM-2 sequence components and melting temperature),
  `enzyme_sequence`, `enzyme_id`, `organism`.
* Fit everything inside `train()`. If you need validation data, hold back whole papers
  from what you were given — `paper_id` is on every training record for exactly that.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any

# Must match benchmark/config.yaml. Returning anything off this grid is rejected.
GRID = [20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0]
TOLERANCE = 5.0          # a recommendation counts as correct within this many degrees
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

    optimal_data : records with "best_temperature" (the target), "polymer", "features"
    pairwise_data: records with "temperature_1", "temperature_2" and "preferred" (1 or 2)
                   — a comparison, not an optimum. Unused by this baseline.
    """
    by_polymer: dict[str, list[float]] = defaultdict(list)
    everything: list[float] = []
    for r in optimal_data:
        t = r.get("best_temperature")
        if t is None:
            continue
        everything.append(float(t))
        if r.get("polymer"):
            by_polymer[str(r["polymer"])].append(float(t))

    return {
        "orders": {p: _greedy_cover(v) for p, v in by_polymer.items()
                   if len(v) >= MIN_PER_POLYMER},
        "counts": {p: len(v) for p, v in by_polymer.items()},
        "fallback": _greedy_cover(everything),
    }


def predict(model: dict[str, Any], sample: dict[str, Any]) -> list[float]:
    """Return exactly three distinct grid temperatures, best first.

    `sample` carries polymer, enzyme_id, enzyme_sequence, organism and features. It does
    NOT carry the target, the paper id, or the temperatures the author tested.
    """
    polymer = sample.get("polymer")
    order = model["orders"].get(str(polymer)) if polymer else None
    return list(order if order else model["fallback"])


# Optional. Implementing it adds a pairwise-accuracy column to your result, which is a
# diagnostic only — it does not affect the OpenPlastic Score, and leaving it out costs
# nothing on the leaderboard. This baseline has no notion of a per-temperature score,
# so it does not implement it.
#
# def score_temperature(model, sample, temperature):
#     """Relative degradation score at this temperature — higher means better."""
#     raise NotImplementedError
