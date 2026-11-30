"""No-input baseline: the commonest reported temperatures, ignoring every feature.

This is the floor any model must clear. It looks only at the distribution of
`best_temperature` in the CURRENT TRAINING FOLD — never the test fold, never the whole
dataset — and returns the three grid points that cover the most training labels.

The greedy selection matters. Picking the three most frequent grid points separately
would choose three neighbours covering largely the same labels, because the tolerance is
5 C and the grid is spaced 10 C. Choosing greedily by *additional* labels covered gives
three recommendations that spread out, which is what three experiments should do.
"""
from __future__ import annotations

from typing import Any

GRID = [20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0]
TOLERANCE = 5.0
N = 3


def _greedy_cover(targets: list[float], grid: list[float], n: int,
                  tol: float) -> list[float]:
    """Pick n grid points covering as many targets as possible, best first."""
    remaining = list(targets)
    chosen: list[float] = []
    for _ in range(n):
        best, best_hits = None, -1
        for g in grid:
            if g in chosen:
                continue
            hits = sum(1 for t in remaining if abs(t - g) <= tol)
            if hits > best_hits:
                best, best_hits = g, hits
        if best is None:
            break
        chosen.append(best)
        remaining = [t for t in remaining if abs(t - best) > tol]
    for g in grid:                      # pad if the data was degenerate
        if len(chosen) == n:
            break
        if g not in chosen:
            chosen.append(g)
    return chosen[:n]


def train(optimal_data: list[dict[str, Any]],
          pairwise_data: list[dict[str, Any]]) -> dict[str, Any]:
    targets = [float(r["best_temperature"]) for r in optimal_data
               if r.get("best_temperature") is not None]
    return {"order": _greedy_cover(targets, GRID, N, TOLERANCE),
            "n_train": len(targets)}


def predict(model: dict[str, Any], sample: dict[str, Any]) -> list[float]:
    return list(model["order"])
