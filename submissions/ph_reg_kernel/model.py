"""pH-RegKernel: a single continuous pH point regressor (ph_v0.5 contract).

Port of submissions/openplastic_reg_kernel (the temperature benchmark's website model)
to the optimal-pH task. Per the phase rules, the ARCHITECTURE and hyperparameters are
reused; no temperature regression weight or calibration is transferred - the regressor
is retrained from scratch on this fold's pH labels.

One step now. A LightGBM L1 regressor (conditional-median objective) predicts one pH
from the record's features, and that value is returned exactly as computed - no
rounding, no grid, no residual spreading. (The ph_v0.4 version spread the point over
the candidate grid to rank three recommendations; under single-value regression
scoring the point itself is the answer, so the spread machinery is gone. The trained
regressor is unchanged: same objective, features and seed, fit on all training rows.)

Nothing outside the training fold is touched.

Categorical features are label-encoded against the categories present in training;
values unseen in training become missing, which LightGBM handles natively. Missing
values are never filled with zero. PAZY rows carry few features (the source does not
provide them); the NaN handling is what makes one model work across both label sources.
"""
from __future__ import annotations

from statistics import median
from typing import Any

import numpy as np

SEED = 0
DEFAULT_PH = 7.0         # only for a degenerate fold with no labels at all

LGB_PARAMS = dict(objective="l1", n_estimators=300, learning_rate=0.03, num_leaves=15,
                  min_child_samples=10, subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.8, verbose=-1, random_state=SEED)


def _feature_names(records: list[dict[str, Any]]) -> list[str]:
    names: set[str] = set()
    for r in records:
        names.update(r.get("features", {}))
    return sorted(names)


def _is_categorical(records: list[dict[str, Any]], name: str) -> bool:
    for r in records:
        v = r.get("features", {}).get(name)
        if v is not None:
            return isinstance(v, str)
    return False


def _encode(records: list[dict[str, Any]], names: list[str],
            cat_levels: dict[str, dict[str, int]]) -> np.ndarray:
    out = np.full((len(records), len(names)), np.nan, dtype=float)
    for i, r in enumerate(records):
        feats = r.get("features", {})
        for j, name in enumerate(names):
            v = feats.get(name)
            if v is None:
                continue
            if name in cat_levels:
                code = cat_levels[name].get(str(v))      # unseen category -> missing
                if code is not None:
                    out[i, j] = code
            elif isinstance(v, (int, float)) and not isinstance(v, bool):
                out[i, j] = float(v)
    return out


def train(optimal_data: list[dict[str, Any]],
          pairwise_data: list[dict[str, Any]]) -> dict[str, Any]:
    import lightgbm as lgb

    rows = [r for r in optimal_data if r.get("best_ph") is not None]
    names = _feature_names(rows)
    cat_names = [n for n in names if _is_categorical(rows, n)]
    cat_levels = {
        n: {v: i for i, v in enumerate(sorted({
            str(r["features"][n]) for r in rows
            if r.get("features", {}).get(n) is not None}))}
        for n in cat_names
    }

    labels = [float(r["best_ph"]) for r in rows]
    fallback = float(median(labels)) if labels else DEFAULT_PH

    final = lgb.LGBMRegressor(**LGB_PARAMS)
    final.fit(_encode(rows, names, cat_levels), np.array(labels),
              categorical_feature=[names.index(n) for n in cat_names])

    return {"model": final, "names": names, "cat_levels": cat_levels,
            "fallback": fallback}


def predict(model: dict[str, Any], sample: dict[str, Any]) -> float:
    """Return one continuous optimal-pH value (no rounding, no grid)."""
    try:
        x = _encode([sample], model["names"], model["cat_levels"])
        return float(model["model"].predict(x)[0])
    except Exception:
        return float(model["fallback"])
