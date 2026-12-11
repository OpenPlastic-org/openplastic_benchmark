"""Canonical Ridge Regression baseline for temperature, optimal pH and degradation.

One linear model with the same transparent preprocessing for every task:

* numeric and categorical fields are read from the record's model-facing ``features``
  block (temperature and pH) or from the endpoint-aware degradation input view;
* amino-acid composition, log sequence length and deterministic hashed dipeptide
  fractions are computed from the raw sequence, so a record without precomputed
  embeddings is still usable;
* polymer identity and polymer class are one-hot encoded when present;
* missing numeric values stay missing at the input boundary and are median-imputed
  inside the training fold, with an explicit missingness indicator; missing
  categories get their own level.  Nothing is zero-filled.

All preprocessing (medians, category levels, scaler, target scale) is fitted inside
``train`` on that fold's records only.  Hyperparameters are fixed (alpha=10, SVD
solver) and no outer-fold information is read.

Temperature returns the three grid points nearest to the scalar prediction (ties
prefer the lower value).  Optimal pH returns the continuous scalar, clipped to the
physical scale.  Degradation fits one regressor per endpoint and returns the
percentage requested by the evaluator; endpoint identity is never a feature.
"""
from __future__ import annotations

from collections import Counter
from statistics import median
from typing import Any

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

AA = "ACDEFGHIKLMNPQRSTVWY"
GRID = [20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0]
ALPHA = 10.0
SEED = 2026
DEFAULT_TEMPERATURE = 50.0
DEFAULT_PH = 7.0
DEGRADATION_ENDPOINTS = (
    "mass_loss_percent",
    "depolymerization_percent",
    "conversion_percent",
)


def _is_number(value: Any) -> bool:
    return (isinstance(value, (int, float, np.number))
            and not isinstance(value, bool)
            and np.isfinite(float(value)))


def _clean_sequence(sequence: Any) -> str:
    return "".join(a for a in str(sequence or "").upper() if a in AA)


def _raw_features(record: dict[str, Any]) -> dict[str, Any]:
    """Model-facing feature map, independent of task-specific storage layout."""
    out: dict[str, Any] = {}
    for key, value in (record.get("features") or {}).items():
        if value is None:
            continue
        if isinstance(value, str) or _is_number(value):
            out[f"f:{key}"] = value

    # Top-level identity/context used by the degradation view (and safe elsewhere).
    for key in ("polymer", "polymer_class"):
        value = record.get(key)
        if value not in (None, ""):
            out[f"top:{key}"] = str(value)

    # Temperature and pH supply a schema-governed ``features`` block, which already
    # contains the shipped ESM-2 components and the allowed context.  Add explicit
    # sequence descriptors only when there is no such block (the degradation view
    # stores sequence, polymer and embedding at the top level).  This keeps the
    # linear model on the same information set as the LightGBM counterpart.
    if not (record.get("features") or {}):
        sequence = _clean_sequence(record.get("enzyme_sequence"))
        if sequence:
            counts = Counter(sequence)
            length = len(sequence)
            out["seq:log_length"] = np.log1p(length)
            for amino_acid in AA:
                out[f"seq:aa_{amino_acid}"] = counts[amino_acid] / length
            dipeptide = np.zeros(64)
            for left, right in zip(sequence, sequence[1:]):
                dipeptide[(AA.index(left) * 20 + AA.index(right)) % 64] += 1
            if length > 1:
                dipeptide /= length - 1
            for index, value in enumerate(dipeptide):
                out[f"seq:dp_{index:02d}"] = float(value)

        embedding = record.get("sequence_embedding")
        if isinstance(embedding, (list, tuple)):
            for index, value in enumerate(embedding[:16]):
                if _is_number(value):
                    out[f"emb:{index:02d}"] = float(value)
    return out


def _column_kinds(raw: list[dict[str, Any]]) -> tuple[list[str], list[str]]:
    keys = sorted({key for row in raw for key in row})
    numeric, categorical = [], []
    for key in keys:
        values = [row[key] for row in raw if key in row]
        if any(isinstance(value, str) for value in values):
            categorical.append(key)
        elif any(_is_number(value) for value in values):
            numeric.append(key)
    return numeric, categorical


def _numeric_matrix(raw: list[dict[str, Any]], keys: list[str]) -> np.ndarray:
    matrix = np.full((len(raw), len(keys)), np.nan, dtype=float)
    for i, row in enumerate(raw):
        for j, key in enumerate(keys):
            value = row.get(key)
            if _is_number(value):
                matrix[i, j] = float(value)
    return matrix


def _categorical_matrix(raw: list[dict[str, Any]], keys: list[str]) -> np.ndarray:
    matrix = np.empty((len(raw), len(keys)), dtype=object)
    for i, row in enumerate(raw):
        for j, key in enumerate(keys):
            value = row.get(key)
            matrix[i, j] = value if isinstance(value, str) and value else "__missing__"
    return matrix


def _fit_regressor(rows: list[dict[str, Any]], target: str) -> dict[str, Any] | None:
    usable = [row for row in rows if row.get(target) is not None
              and np.isfinite(float(row[target]))]
    if not usable:
        return None
    raw = [_raw_features(row) for row in usable]
    numeric_keys, categorical_keys = _column_kinds(raw)
    labels = np.asarray([float(row[target]) for row in usable], dtype=float)

    numeric = _numeric_matrix(raw, numeric_keys)
    missing = np.isnan(numeric)
    medians = (np.nanmedian(numeric, axis=0) if numeric.size else np.array([]))
    medians = np.where(np.isfinite(medians), medians, 0.0)
    numeric = np.where(missing, medians, numeric)

    blocks = [numeric, missing.astype(float)] if numeric.size else []
    encoder = None
    if categorical_keys:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        encoder.fit(_categorical_matrix(raw, categorical_keys))
        blocks.append(encoder.transform(_categorical_matrix(raw, categorical_keys)))
    matrix = np.hstack(blocks) if blocks else np.zeros((len(usable), 0))

    bundle: dict[str, Any] = {
        "numeric_keys": numeric_keys,
        "categorical_keys": categorical_keys,
        "medians": medians,
        "encoder": encoder,
        "fallback": float(labels.mean()),
        "target_mean": float(labels.mean()),
        "target_scale": float(labels.std()) or 1.0,
        "regressor": None,
        "scaler": None,
        "n_train": len(usable),
    }
    if matrix.shape[1] == 0 or len(usable) < 2:
        return bundle

    scaler = StandardScaler()
    scaled = scaler.fit_transform(matrix)
    regressor = Ridge(alpha=ALPHA, solver="svd")
    with threadpool_limits(limits=1):
        regressor.fit(scaled, (labels - bundle["target_mean"]) / bundle["target_scale"])
    bundle["scaler"] = scaler
    bundle["regressor"] = regressor
    return bundle


def _predict_regressor(bundle: dict[str, Any] | None,
                       sample: dict[str, Any],
                       fallback: float) -> float:
    if bundle is None or bundle.get("regressor") is None:
        return float(fallback)
    raw = [_raw_features(sample)]
    numeric = _numeric_matrix(raw, bundle["numeric_keys"])
    missing = np.isnan(numeric)
    numeric = np.where(missing, bundle["medians"], numeric)
    blocks = [numeric, missing.astype(float)] if numeric.size else []
    if bundle["categorical_keys"]:
        blocks.append(bundle["encoder"].transform(
            _categorical_matrix(raw, bundle["categorical_keys"])))
    matrix = np.hstack(blocks) if blocks else np.zeros((1, 0))
    if matrix.shape[1] == 0:
        return float(fallback)
    scaled = bundle["scaler"].transform(matrix)
    value = (float(bundle["regressor"].predict(scaled)[0])
             * bundle["target_scale"] + bundle["target_mean"])
    return value if np.isfinite(value) else float(fallback)


def _temperature_top3(value: float) -> list[float]:
    return sorted(GRID, key=lambda point: (abs(point - value), point))[:3]


def _task(rows: list[dict[str, Any]]) -> str:
    if any(row.get("best_temperature") is not None for row in rows):
        return "temperature"
    if any(row.get("best_ph") is not None for row in rows):
        return "ph"
    if any(row.get("degradation_percent") is not None for row in rows):
        return "degradation"
    raise ValueError("no recognised task labels in training data")


def train(optimal_data: list[dict[str, Any]],
          pairwise_data: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    task = _task(optimal_data)
    if task == "temperature":
        bundle = _fit_regressor(optimal_data, "best_temperature")
        fallback = bundle["fallback"] if bundle else DEFAULT_TEMPERATURE
        return {"task": task, "bundle": bundle, "fallback": fallback}
    if task == "ph":
        bundle = _fit_regressor(optimal_data, "best_ph")
        fallback = bundle["fallback"] if bundle else DEFAULT_PH
        return {"task": task, "bundle": bundle, "fallback": fallback}

    by_endpoint: dict[str, list[dict[str, Any]]] = {}
    for row in optimal_data:
        if row.get("degradation_percent") is None:
            continue
        by_endpoint.setdefault(str(row.get("endpoint") or "endpoint"), []).append(row)
    bundles = {endpoint: _fit_regressor(rows, "degradation_percent")
               for endpoint, rows in by_endpoint.items()}
    fallbacks = {
        endpoint: (bundle["fallback"] if bundle else
                   (float(median([float(r["degradation_percent"]) for r in rows]))
                    if rows else 50.0))
        for endpoint, (rows, bundle) in
        ((endpoint, (by_endpoint[endpoint], bundles[endpoint]))
         for endpoint in sorted(bundles))
    }
    return {"task": task, "bundles": bundles, "fallbacks": fallbacks,
            "endpoints": sorted(bundles),
            "n_train_records": {endpoint: len(rows)
                                for endpoint, rows in by_endpoint.items()}}


def predict(model: dict[str, Any], sample: dict[str, Any],
            endpoint: str | None = None):
    task = model["task"]
    if task == "temperature":
        value = _predict_regressor(model["bundle"], sample, model["fallback"])
        return _temperature_top3(value)
    if task == "ph":
        value = _predict_regressor(model["bundle"], sample, model["fallback"])
        return float(np.clip(value, 0.0, 14.0))
    if task == "degradation":
        selected = str(endpoint)
        if selected not in model["bundles"] and len(model["bundles"]) == 1:
            selected = next(iter(model["bundles"]))
        value = _predict_regressor(model["bundles"].get(selected), sample,
                                   model["fallbacks"].get(selected, 50.0))
        return float(np.clip(value, 0.0, 100.0))
    raise ValueError(f"unknown task {task!r}")
