"""Submission adapter for the shared identity/sequence + polymer lookup baseline.

The implementation lives in ``scripts/baseline_models.py`` because the same lookup is
used for temperature, pH and degradation. This adapter exposes the instance matching the
training labels the evaluator hands it: ``best_temperature`` selects the temperature
model, ``best_ph`` selects the optimal-pH model and ``degradation_percent`` selects the
degradation model. Selecting on the available label is unambiguous — every benchmark
task supplies exactly one target family — and keeps one canonical directory for all
three tasks, as declared in ``model_catalog.json``.

The degradation evaluator calls ``train`` once per fold with all three endpoints. The
lookup keeps one table per endpoint, so endpoint identity is preserved; ``predict`` is
routed by the endpoint the evaluator asks for.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import baseline_models as B  # noqa: E402


def train(optimal_data: list[dict[str, Any]],
          pairwise_data: list[dict[str, Any]]) -> dict[str, Any]:
    """Fit the tiered lookup on this fold's training records for the task at hand."""
    rows = list(optimal_data)
    if any(row.get("best_temperature") is not None for row in rows):
        return B.fit_temperature(rows)
    if any(row.get("best_ph") is not None for row in rows):
        return B.fit_ph(rows)
    if any(row.get("degradation_percent") is not None for row in rows):
        # Endpoint identity is preserved inside fit_degradation: one table per
        # endpoint, never a pooled percentage table.
        return B.fit_degradation(rows)
    raise ValueError(
        "identity_polymer_baseline found no best_temperature, best_ph or "
        "degradation_percent labels in the training records")


def predict(model: dict[str, Any], sample: dict[str, Any],
            endpoint: str | None = None) -> list[float] | float | dict[str, float]:
    """Return three grid temperatures, one continuous pH or one endpoint percentage."""
    view = B.sample_view(sample)
    if model.get("task") == "ph":
        return B.predict_ph(model, view)
    if model.get("task") == "degradation":
        return B.predict_degradation(model, view, endpoint)
    return B.predict_temperature(model, view)
