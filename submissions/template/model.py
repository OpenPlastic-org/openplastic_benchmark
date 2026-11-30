"""Submission template — copy this directory, rename it, and fill in the two functions.

Run it locally before opening a pull request:

    python -m benchmark.evaluate --model submissions/my_model

What you are given
------------------
`train(optimal_data, pairwise_data)` receives the TRAINING portion of both datasets as
lists of parsed JSON records, with their labels. Papers in the test fold have been
removed from both lists, so you may use them freely.

`predict(model, sample)` receives one record with the target and all source identifiers
stripped out. Return exactly three DISTINCT temperatures from the configured grid,
ordered best first.

Rules worth knowing
-------------------
* Any tuning, feature selection, scaling or imputation must be fitted inside `train`,
  from the data you were handed. Fitting anything on the full dataset is leakage.
* `train` is called once per fold (15 times in total), so keep it reasonably quick.
* Declare any external data or pretrained weights in metadata.json.
"""
from __future__ import annotations

from typing import Any

GRID = [20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0]


def train(optimal_data: list[dict[str, Any]],
          pairwise_data: list[dict[str, Any]]) -> Any:
    """Fit on this fold's training data and return whatever `predict` needs.

    optimal_data : records with "best_temperature" (the target) and "features"
    pairwise_data: records with "temperature_1", "temperature_2" and "preferred"
                   (1 or 2). A comparison, not an optimum.
    """
    counts = {g: 0 for g in GRID}
    for r in optimal_data:
        t = r.get("best_temperature")
        if t is None:
            continue
        nearest = min(GRID, key=lambda g: abs(g - float(t)))
        counts[nearest] += 1
    return sorted(GRID, key=lambda g: -counts[g])[:3]


def predict(model: Any, sample: dict[str, Any]) -> list[float]:
    """Return exactly three distinct temperatures, best first.

    `sample` has: polymer, enzyme_id, enzyme_sequence, organism, features{...}.
    It does NOT have the target, the paper id, or the tested temperatures.
    """
    return list(model)


# Optional. Implement it to appear in the pairwise-accuracy diagnostic column; it does
# not affect the official score, and omitting it costs you nothing on the leaderboard.
#
# def score_temperature(model, sample, temperature):
#     """Relative degradation score at this temperature — higher means better."""
#     raise NotImplementedError
