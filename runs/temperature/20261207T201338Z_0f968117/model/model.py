"""Submission adapter for the shared identity/sequence + polymer lookup baseline.

The implementation lives in ``scripts/baseline_models.py`` because the same lookup is
used for temperature, pH and degradation. This adapter exposes the temperature instance
through the standard submission interface so the canonical evaluator can run it
alongside the other four temperature models without special cases.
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
    """Fit the tiered temperature lookup on this fold's training records."""
    return B.fit_temperature(optimal_data)


def predict(model: dict[str, Any], sample: dict[str, Any]) -> list[float]:
    """Return three distinct grid temperatures from the most specific tier."""
    return B.predict_temperature(model, B.sample_view(sample))
