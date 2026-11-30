"""Plastic-only baseline: temperatures that worked for this polymer, nothing else.

Same greedy coverage selection as the no-input baseline, but applied to the subset of
training labels for the sample's polymer. Polymers with too few training labels fall
back to the global order, because a greedy choice over three labels is noise.

Everything is estimated from the current training fold. No test label and no record
from outside the fold is ever consulted.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any

GRID = [20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0]
TOLERANCE = 5.0
N = 3
MIN_PER_POLYMER = 8          # below this, the polymer-specific order is not trustworthy


def _greedy_cover(targets: list[float], grid: list[float], n: int,
                  tol: float) -> list[float]:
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
    for g in grid:
        if len(chosen) == n:
            break
        if g not in chosen:
            chosen.append(g)
    return chosen[:n]


def train(optimal_data: list[dict[str, Any]],
          pairwise_data: list[dict[str, Any]]) -> dict[str, Any]:
    by_polymer: dict[str, list[float]] = defaultdict(list)
    everything: list[float] = []
    for r in optimal_data:
        t = r.get("best_temperature")
        if t is None:
            continue
        t = float(t)
        everything.append(t)
        polymer = r.get("polymer")
        if polymer:
            by_polymer[str(polymer)].append(t)

    orders = {p: _greedy_cover(v, GRID, N, TOLERANCE)
              for p, v in by_polymer.items() if len(v) >= MIN_PER_POLYMER}
    return {
        "orders": orders,
        "counts": {p: len(v) for p, v in by_polymer.items()},
        "fallback": _greedy_cover(everything, GRID, N, TOLERANCE),
    }


def predict(model: dict[str, Any], sample: dict[str, Any]) -> list[float]:
    polymer = sample.get("polymer")
    order = model["orders"].get(str(polymer)) if polymer else None
    return list(order if order else model["fallback"])
