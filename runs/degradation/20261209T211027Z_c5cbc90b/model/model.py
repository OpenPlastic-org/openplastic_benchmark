"""Enzyme-identity prior for temperature, optimal pH and degradation.

The only input this model reads is the enzyme's identity:

    enzyme identity -> PlasticDB ``enzyme_id`` when present, otherwise the SHA-256 of
                       the confirmed ``enzyme_sequence`` (never invented)

The polymer, sequence composition, ESM components and assay fields are deliberately
ignored. Training builds one prior per enzyme identity from the fold's own labels:

    temperature -> that enzyme's reported-best-temperature counts
    optimal pH  -> that enzyme's mean best pH
    degradation -> one mean per endpoint for that enzyme

Prediction uses the enzyme's table. If the enzyme never appears in the training fold,
the model falls back to the global training prior (all-fold label counts for
temperature, the all-fold mean for pH and for each degradation endpoint). It never
falls back to a polymer group, and there are no fitted weights.

Everything is fitted inside ``train`` so the outer test fold never contributes.
"""
from __future__ import annotations

import hashlib
from typing import Any, Iterable

TEMPERATURE_GRID = [20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0]
TEMPERATURE_TOLERANCE = 5.0
DEFAULT_ORDER = [40.0, 50.0, 60.0]
DEGRADATION_ENDPOINTS = (
    "mass_loss_percent",
    "depolymerization_percent",
    "conversion_percent",
)


def enzyme_key(sample: dict[str, Any]) -> str | None:
    """Stable enzyme identity; a sequence digest only when no id exists."""
    enzyme_id = sample.get("enzyme_id")
    if enzyme_id not in (None, ""):
        return f"id:{enzyme_id}"
    sequence = sample.get("enzyme_sequence")
    if isinstance(sequence, str) and sequence.strip():
        digest = hashlib.sha256(sequence.strip().encode()).hexdigest()[:20]
        return f"seq:{digest}"
    return None


def _weighted_median(targets: list[tuple[float, float]]) -> float:
    ordered = sorted(targets)
    total = sum(weight for _, weight in ordered)
    acc = 0.0
    for label, weight in ordered:
        acc += weight
        if acc >= total / 2.0:
            return label
    return ordered[-1][0]


def _greedy_cover(targets: list[tuple[float, float]], grid: list[float],
                  tolerance: float, n: int = 3) -> list[float]:
    """Pick n distinct grid points covering the most remaining label weight."""
    remaining = list(targets)
    chosen: list[float] = []
    while len(chosen) < n:
        center = _weighted_median(remaining) if remaining else 50.0
        best, best_key = None, None
        for point in grid:
            if point in chosen:
                continue
            gain = sum(weight for label, weight in remaining
                       if abs(label - point) <= tolerance)
            key = (gain, -abs(point - center), -point)
            if best_key is None or key > best_key:
                best, best_key = point, key
        if best is None:
            break
        chosen.append(best)
        remaining = [(label, weight) for label, weight in remaining
                     if abs(label - best) > tolerance]
    if len(chosen) < n:  # degenerate training labels: pad deterministically
        center = _weighted_median(targets) if targets else 50.0
        for point in sorted(grid, key=lambda p: (abs(p - center), p)):
            if point not in chosen:
                chosen.append(point)
            if len(chosen) == n:
                break
    return chosen[:n]


def _bump_count(table: dict[str, dict[str, int]], key: str, label: float) -> None:
    cell = table.setdefault(key, {})
    text = f"{label:g}"
    cell[text] = cell.get(text, 0) + 1


def _bump_sum(table: dict[str, list[float]], key: str, value: float) -> None:
    cell = table.setdefault(key, [0.0, 0])
    cell[0] += float(value)
    cell[1] += 1


def _mean(cell: list[float] | None, fallback: float) -> float:
    if not cell or not cell[1]:
        return fallback
    return cell[0] / cell[1]


def fit_temperature(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    per_enzyme: dict[str, dict[str, int]] = {}
    global_counts: dict[str, int] = {}
    used = 0
    for row in rows:
        label = row.get("best_temperature")
        if label is None:
            continue
        label = round(float(label), 1)
        used += 1
        key = enzyme_key(row)
        if key:
            _bump_count(per_enzyme, key, label)
        text = f"{label:g}"
        global_counts[text] = global_counts.get(text, 0) + 1
    return {
        "task": "temperature",
        "grid": list(TEMPERATURE_GRID),
        "tolerance": TEMPERATURE_TOLERANCE,
        "per_enzyme": per_enzyme,
        "global": global_counts,
        "n_train_records": used,
        "n_train_papers": len({row.get("paper_id") for row in rows}),
        "missing_identity": "global_prior",
    }


def fit_regression(rows: Iterable[dict[str, Any]], value_key: str) -> dict[str, Any]:
    per_enzyme: dict[str, list[float]] = {}
    global_sum: list[float] = [0.0, 0]
    used = 0
    for row in rows:
        value = row.get(value_key)
        if value is None:
            continue
        used += 1
        key = enzyme_key(row)
        if key:
            _bump_sum(per_enzyme, key, float(value))
        global_sum[0] += float(value)
        global_sum[1] += 1
    return {
        "per_enzyme": per_enzyme,
        "global": global_sum,
        "n_train_records": used,
        "n_train_papers": len({row.get("paper_id") for row in rows}),
    }


def fit_ph(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    rows = list(rows)
    fitted = fit_regression(rows, "best_ph")
    return {"task": "ph", **fitted, "missing_identity": "global_prior"}


def fit_degradation_endpoint(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    rows = list(rows)
    per_enzyme: dict[str, list[float]] = {}
    global_sum: list[float] = [0.0, 0]
    used = 0
    for row in rows:
        value = row.get("degradation_percent")
        if value is None:
            continue
        used += 1
        key = enzyme_key(row)
        if key:
            _bump_sum(per_enzyme, key, float(value))
        global_sum[0] += float(value)
        global_sum[1] += 1
    return {
        "task": "degradation",
        "per_enzyme": per_enzyme,
        "global": global_sum,
        "endpoint": rows[0].get("endpoint") if rows else None,
        "n_train_records": used,
        "n_train_papers": len({row.get("paper_id") for row in rows}),
        "missing_identity": "global_prior",
    }


def fit_degradation(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    rows = list(rows)
    tables = {
        endpoint: fit_degradation_endpoint(
            row for row in rows if row.get("endpoint") == endpoint)
        for endpoint in DEGRADATION_ENDPOINTS
    }
    if not any(table["n_train_records"] for table in tables.values()):
        # Older evaluators may hand a flat endpoint-tagged frame without an
        # endpoint column match; keep one endpoint table rather than mixing labels.
        tables = {"endpoint": fit_degradation_endpoint(rows)}
    return {
        "task": "degradation",
        "endpoints": list(tables),
        "tables": tables,
        "n_train_records": sum(table["n_train_records"] for table in tables.values()),
        "n_train_papers": len({row.get("paper_id") for row in rows}),
        "missing_identity": "global_prior",
    }


def train(optimal_data: list[dict[str, Any]],
          pairwise_data: list[dict[str, Any]]) -> dict[str, Any]:
    """Fit the identity prior on this fold's training labels for the task at hand."""
    rows = list(optimal_data)
    if any(row.get("best_temperature") is not None for row in rows):
        return fit_temperature(rows)
    if any(row.get("best_ph") is not None for row in rows):
        return fit_ph(rows)
    if any(row.get("degradation_percent") is not None for row in rows):
        return fit_degradation(rows)
    raise ValueError(
        "enzyme_prior found no best_temperature, best_ph or degradation_percent "
        "labels in the training records")


def predict_temperature(model: dict[str, Any],
                        sample: dict[str, Any]) -> list[float]:
    key = enzyme_key(sample)
    counts = (model["per_enzyme"].get(key) if key else None) or model["global"]
    if not counts:
        return list(DEFAULT_ORDER)
    targets = [(float(label), float(count)) for label, count in counts.items()]
    return _greedy_cover(targets, list(model["grid"]),
                         float(model["tolerance"]), 3)


def predict_ph(model: dict[str, Any], sample: dict[str, Any]) -> float:
    key = enzyme_key(sample)
    cell = (model["per_enzyme"].get(key) if key else None) or model["global"]
    value = _mean(cell, 7.0)
    return float(min(14.0, max(0.0, value)))


def predict_degradation(model: dict[str, Any], sample: dict[str, Any],
                        endpoint: str | None = None) -> float | dict[str, float]:
    lookup = endpoint
    if lookup not in model["tables"] and "endpoint" in model["tables"]:
        lookup = "endpoint"
    if lookup is None or lookup not in model["tables"]:
        raise ValueError(f"unknown degradation endpoint {endpoint!r}")
    table = model["tables"][lookup]
    key = enzyme_key(sample)
    cell = (table["per_enzyme"].get(key) if key else None) or table["global"]
    value = _mean(cell, 0.0)
    return float(min(100.0, max(0.0, value)))


def predict(model: dict[str, Any], sample: dict[str, Any],
            endpoint: str | None = None) -> list[float] | float:
    if model.get("task") == "ph":
        return predict_ph(model, sample)
    if model.get("task") == "degradation":
        return predict_degradation(model, sample, endpoint)
    return predict_temperature(model, sample)
