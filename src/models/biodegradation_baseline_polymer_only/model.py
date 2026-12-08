"""Baseline-PolymerOnly — the biodegradation reference baseline and starting point.

    cp -r src/models/biodegradation_baseline_polymer_only src/models/my_model

This is a complete, working submission. It uses nothing but the polymer, which makes it
the bar a model has to clear: if yours cannot beat it, it has learned nothing from the
enzyme sequence, the ESM-2 components or the polymer class.

How it works
------------
The evaluator calls ``train()`` ONCE per fold with all three endpoints together. This
model keeps the endpoint identity and fits one polymer-median table per endpoint, so
mass loss, depolymerization and conversion never share labels. For each polymer it takes
the median reported percentage in that endpoint's CURRENT TRAINING FOLD. Polymers with
fewer than MIN_PER_POLYMER training labels fall back to that endpoint's overall median,
because a median over a handful of assays is noise. The same fallback handles an unseen
polymer at prediction time.

Prediction is routed by the held-out record's endpoint: the evaluator passes it to
``predict(model, sample, endpoint)``. The endpoint is not part of ``sample`` and is
never a feature; it is the task selector that the old one-model-per-endpoint evaluator
applied implicitly.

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
* `train()` receives every endpoint at once, with labels and the endpoint id. Keep the
  endpoint separate when you fit; do not pool raw percentages across endpoints.
* `predict()` receives the feature sample and the endpoint to answer. It only reads
  `sample["polymer"]`; everything else is available and unused: `enzyme_sequence`, the
  16 supplied ESM-2 sequence components, and `polymer_class`.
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


def _fit_endpoint(records: list[dict[str, Any]]) -> dict[str, Any]:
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
        return {"medians": {}, "counts": {}, "fallback": None, "n_records": 0}

    return {
        "medians": {p: float(median(v)) for p, v in by_polymer.items()
                    if len(v) >= MIN_PER_POLYMER},
        "counts": {p: len(v) for p, v in by_polymer.items()},
        "fallback": float(median(everything)),
        "n_records": len(everything),
    }


def train(records: list[dict[str, Any]],
          pairwise_data: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Fit one polymer-median table per endpoint on this fold's training records.

    records       : all endpoint rows for the fold. Each row carries
                    "degradation_percent" (the target), "endpoint", "polymer" and
                    "paper_id". Endpoint identity stays inside the model.
    pairwise_data : reserved for the benchmark interface; empty for this task and
                    unused by this baseline.
    """
    by_endpoint: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_endpoint[str(r.get("endpoint") or "endpoint")].append(r)

    tables = {endpoint: _fit_endpoint(rows)
              for endpoint, rows in by_endpoint.items()}
    global_fallback = None
    for table in tables.values():
        if table["fallback"] is not None:
            global_fallback = (table["fallback"] if global_fallback is None
                               else global_fallback)
    return {
        "task": "degradation",
        "endpoints": sorted(tables),
        "tables": tables,
        "global_fallback": global_fallback,
        "n_train_records": {endpoint: table["n_records"]
                            for endpoint, table in tables.items()},
        "n_train_papers": len({r.get("paper_id") for r in records}),
        "selection": {},
        "selected": {},
    }


def predict(model: dict[str, Any], sample: dict[str, Any],
            endpoint: str | None = None) -> float:
    """Return one percentage in [0, 100] for the requested endpoint.

    `sample` carries enzyme_sequence, sequence_embedding, polymer and polymer_class.
    It does NOT carry the target, the paper id, the endpoint, or any assay condition.
    The endpoint is passed separately by the evaluator as the task selector.
    """
    table = model["tables"].get(str(endpoint)) if endpoint is not None else None
    if table is None:
        # Degenerate compatibility for a single-endpoint fit: only use it when the
        # model really was fitted on one endpoint.
        if endpoint is None and len(model["tables"]) == 1:
            table = next(iter(model["tables"].values()))
        else:
            raise ValueError(f"unknown degradation endpoint {endpoint!r}")
    polymer = sample.get("polymer")
    value = table["medians"].get(str(polymer)) if polymer else None
    if value is None:
        value = table["fallback"]
    if value is None:
        value = model.get("global_fallback")
    if value is None:
        raise ValueError("No training labels")
    return _clip(value)
