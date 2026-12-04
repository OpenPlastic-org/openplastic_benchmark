"""Baseline-PolymerOnly — the biodegradation reference baseline and starting point.

    cp -r submissions/biodegradation_baseline_polymer_only submissions/my_model

This is a complete, working submission. It uses nothing but the polymer, which makes it
the bar a model has to clear: if yours cannot beat it, it has learned nothing from the
enzyme sequence, the ESM-2 components or the polymer class.

How it works
------------
For each polymer, take the median reported degradation percentage for that polymer in
the CURRENT TRAINING FOLD and predict it. Polymers with fewer than MIN_PER_POLYMER
training labels fall back to the median of all training labels, because a median over a
handful of assays is noise. The same fallback handles an unseen polymer at prediction
time.

Why the median
--------------
Degradation percentages are bounded in [0, 100] and strongly skewed: many assays report
near-zero mass loss while others report complete conversion. A mean would be dragged
around by a few extreme values; the median is the robust "typical reported outcome"
for a polymer, and it is the direct continuous-label analogue of the temperature
baseline's most-covered grid points.

What this baseline cannot do
----------------------------
It gives the same answer for every enzyme on a given polymer. It ignores sequence,
enzyme identity and polymer class, and it cannot distinguish assay conditions because
none are supplied. The paper-macro MAE therefore exposes its weakness: papers that
study unusual polymers or unusual conditions are not helped by the global or
polymer-level typical value.

Where to start when adapting it
-------------------------------
* `train()` receives one endpoint at a time, with labels. Endpoint routing happens in
  the evaluator, so the endpoint itself is not a feature.
* `predict()` only reads `sample["polymer"]`. Everything else is available and unused:
  `enzyme_sequence`, the 16 supplied ESM-2 sequence components, and `polymer_class`.
* Fit everything inside `train()`. If you need validation data, hold back whole papers
  from what you were given — `paper_id` is on every training record for exactly that.
"""
from __future__ import annotations

from collections import defaultdict
from statistics import median
from typing import Any

MIN_PER_POLYMER = 8      # below this, a polymer-specific median is not trustworthy
MIN_PERCENT = 0.0
MAX_PERCENT = 100.0


def _clip(value: float) -> float:
    """Keep a prediction inside the task's valid percentage interval."""
    return min(max(float(value), MIN_PERCENT), MAX_PERCENT)


def train(records: list[dict[str, Any]],
          pairwise_data: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Fit on this fold's training records and return what predict() needs.

    records       : one endpoint's records with "degradation_percent" (the target),
                    "polymer" and "paper_id". The evaluator calls train() separately
                    for mass loss, depolymerization and conversion.
    pairwise_data : reserved for the benchmark interface; empty for this task and
                    unused by this baseline.
    """
    by_polymer: dict[str, list[float]] = defaultdict(list)
    everything: list[float] = []
    for r in records:
        value = r.get("degradation_percent")
        if value is None:
            continue
        value = float(value)
        everything.append(value)
        if r.get("polymer"):
            by_polymer[str(r["polymer"])].append(value)

    if not everything:
        raise ValueError("No training labels")

    return {
        "medians": {p: float(median(v)) for p, v in by_polymer.items()
                    if len(v) >= MIN_PER_POLYMER},
        "counts": {p: len(v) for p, v in by_polymer.items()},
        "fallback": float(median(everything)),
    }


def predict(model: dict[str, Any], sample: dict[str, Any]) -> float:
    """Return one percentage in [0, 100].

    `sample` carries enzyme_sequence, sequence_embedding, polymer and polymer_class.
    It does NOT carry the target, the paper id, the endpoint, or any assay condition.
    """
    polymer = sample.get("polymer")
    value = model["medians"].get(str(polymer)) if polymer else None
    return _clip(model["fallback"] if value is None else value)
