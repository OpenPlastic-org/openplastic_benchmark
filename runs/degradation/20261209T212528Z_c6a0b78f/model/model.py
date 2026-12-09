"""LightGBM-RegKernel (degradation): one endpoint-aware point regressor.

The temperature and pH benchmarks both ship a LightGBM L1 (conditional-median)
regressor as their transparent strong baseline. This is the degradation counterpart.
The evaluator calls ``train`` once per fold with all three endpoints; the model fits one
LightGBM regressor per endpoint so mass loss, depolymerization and conversion never
share labels. ``predict`` is routed by the held-out record's endpoint.

Features are the degradation input schema only: amino-acid composition and dipeptide
frequencies from the raw sequence, the 16 shipped ESM-2 sequence components, polymer
identity and polymer class. Missing embedding values stay missing (NaN); nothing is
zero-filled. The endpoint is never a feature.
"""
from __future__ import annotations

from collections import Counter
from statistics import median
from typing import Any

import numpy as np
from sklearn.preprocessing import OneHotEncoder

SEED = 0
AA = "ACDEFGHIKLMNPQRSTVWY"
LGB_PARAMS = dict(objective="l1", n_estimators=300, learning_rate=0.03,
                  num_leaves=15, min_child_samples=10, subsample=0.8,
                  subsample_freq=1, colsample_bytree=0.8, verbose=-1,
                  random_state=SEED)


def _sequence_vector(sequence: Any) -> np.ndarray:
    seq = "".join(a for a in str(sequence or "").upper() if a in AA)
    counts = Counter(seq)
    n = len(seq)
    composition = [np.log1p(n)] + [counts[a] / max(n, 1) for a in AA]
    dipeptide = np.zeros(64)
    for a, b in zip(seq, seq[1:]):
        dipeptide[(AA.index(a) * 20 + AA.index(b)) % 64] += 1
    if n > 1:
        dipeptide /= n - 1
    return np.array(composition + dipeptide.tolist(), dtype=float)


def _numeric(rows: list[dict[str, Any]]) -> np.ndarray:
    out = []
    for row in rows:
        embedding = row.get("sequence_embedding") or []
        emb = [float(v) if v is not None else np.nan for v in embedding[:16]]
        emb += [np.nan] * (16 - len(emb))
        out.append(np.concatenate([_sequence_vector(row.get("enzyme_sequence")), emb]))
    return np.asarray(out, dtype=float)


def _categories(rows: list[dict[str, Any]]) -> np.ndarray:
    return np.asarray([[str(r.get("polymer") or ""),
                        str(r.get("polymer_class") or "")] for r in rows],
                      dtype=object)


def _fit_encoder(rows: list[dict[str, Any]]) -> dict[str, Any]:
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    encoder.fit(_categories(rows))
    return {"polymer": encoder}


def _transform(encoder: dict[str, Any], rows: list[dict[str, Any]]) -> np.ndarray:
    return np.hstack([_numeric(rows),
                      encoder["polymer"].transform(_categories(rows))])


def train(optimal_data: list[dict[str, Any]],
          pairwise_data: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Fit one endpoint-specific LightGBM L1 regressor per endpoint."""
    import lightgbm as lgb

    by_endpoint: dict[str, list[dict[str, Any]]] = {}
    for row in optimal_data:
        if row.get("degradation_percent") is None:
            continue
        by_endpoint.setdefault(str(row.get("endpoint") or "endpoint"),
                               []).append(row)
    if not by_endpoint:
        raise ValueError("No training labels")

    encoder = _fit_encoder(optimal_data)
    models: dict[str, Any] = {}
    fallbacks: dict[str, float] = {}
    for endpoint, rows in sorted(by_endpoint.items()):
        labels = np.array([float(r["degradation_percent"]) for r in rows])
        fallbacks[endpoint] = float(median(labels))
        model = lgb.LGBMRegressor(**LGB_PARAMS)
        model.fit(_transform(encoder, rows), labels)
        models[endpoint] = model

    return {
        "task": "degradation",
        "endpoints": sorted(models),
        "encoder": encoder,
        "models": models,
        "fallbacks": fallbacks,
        "selection": {},
        "selected": {},
        "n_train_records": {ep: len(rows) for ep, rows in by_endpoint.items()},
        "n_train_papers": len({r.get("paper_id") for r in optimal_data}),
    }


def predict(model: dict[str, Any], sample: dict[str, Any],
            endpoint: str | None = None) -> float:
    """Return one percentage in [0, 100] for the requested endpoint."""
    if endpoint is None and len(model.get("models", {})) == 1:
        endpoint = next(iter(model["models"]))
    fitted = model["models"].get(str(endpoint))
    if fitted is None:
        raise ValueError(f"unknown degradation endpoint {endpoint!r}")
    try:
        value = float(fitted.predict(_transform(model["encoder"], [sample]))[0])
    except Exception:
        value = float(model["fallbacks"][str(endpoint)])
    return min(100.0, max(0.0, value))
