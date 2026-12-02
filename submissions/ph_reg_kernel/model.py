"""pH-RegKernel: a point pH regressor spread over the candidate pH grid.

Port of submissions/openplastic_reg_kernel (the temperature benchmark's website model)
to the optimal-pH task. Per the phase rules, the ARCHITECTURE and hyperparameters are
reused; no temperature regression weight, residual or calibration is transferred - the
regressor is retrained from scratch on this fold's pH labels, and the residual
distribution that does the spreading is re-measured in pH units.

Two steps. A LightGBM L1 regressor predicts a single pH from the record's features.
That point is then spread across the seventeen candidates using the regressor's own
error distribution, measured on a slice of TRAINING papers held back for the purpose -
so the spread reflects the mistakes this model actually makes on papers it has not
seen, rather than an assumed shape. Ranking the candidates by the resulting probability
gives the three recommendations.

Nothing outside the training fold is touched: the internal calibration split is taken
from the training papers the evaluator handed over.

Categorical features are label-encoded against the categories present in training;
values unseen in training become missing, which LightGBM handles natively. Missing
values are never filled with zero. PAZY rows carry few features (the source does not
provide them); the NaN handling is what makes one model work across both label sources.
"""
from __future__ import annotations

from typing import Any

import numpy as np

GRID = np.array([3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0,
                 9.5, 10.0, 10.5, 11.0])
KERNEL_BW = 0.5          # width of the bump each residual contributes, in pH units
                         # (= the tolerance = one grid step, as in the temperature port)
CAL_FRACTION = 0.3       # share of training papers reserved for measuring residuals
SEED = 0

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


def _spread(pred: np.ndarray, resid: np.ndarray) -> np.ndarray:
    d = GRID[None, :] - pred[:, None]
    w = np.exp(-0.5 * ((d[:, :, None] - resid[None, None, :]) / KERNEL_BW) ** 2)
    p = w.mean(axis=2)
    return p / p.sum(axis=1, keepdims=True)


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

    # Hold back whole training papers to measure residuals; never individual rows.
    papers = sorted({r["paper_id"] for r in rows})
    rng = np.random.default_rng(SEED)
    rng.shuffle(papers)
    n_cal = max(1, int(round(len(papers) * CAL_FRACTION)))
    cal_papers = set(papers[:n_cal])
    proper = [r for r in rows if r["paper_id"] not in cal_papers]
    cal = [r for r in rows if r["paper_id"] in cal_papers]
    if len(proper) < 50 or not cal:
        proper, cal = rows, rows

    y_proper = np.array([float(r["best_ph"]) for r in proper])
    inner = lgb.LGBMRegressor(**LGB_PARAMS)
    inner.fit(_encode(proper, names, cat_levels), y_proper,
              categorical_feature=[names.index(n) for n in cat_names])

    y_cal = np.array([float(r["best_ph"]) for r in cal])
    # snap calibration labels to the prediction grid so residuals are grid-consistent
    step = float(GRID[1] - GRID[0])
    snapped = np.clip(np.round((y_cal - GRID[0]) / step) * step + GRID[0],
                      GRID[0], GRID[-1])
    resid = snapped - inner.predict(_encode(cal, names, cat_levels))

    final = lgb.LGBMRegressor(**LGB_PARAMS)
    final.fit(_encode(rows, names, cat_levels),
              np.array([float(r["best_ph"]) for r in rows]),
              categorical_feature=[names.index(n) for n in cat_names])

    return {"model": final, "names": names, "cat_levels": cat_levels,
            "resid": resid, "fallback": _fallback(rows)}


def _fallback(rows: list[dict[str, Any]]) -> list[float]:
    counts = {g: 0 for g in GRID}
    for r in rows:
        counts[min(GRID, key=lambda g: abs(g - float(r["best_ph"])))] += 1
    return [float(g) for g in sorted(GRID, key=lambda g: -counts[g])[:3]]


def _probabilities(model: dict[str, Any], sample: dict[str, Any]) -> np.ndarray:
    x = _encode([sample], model["names"], model["cat_levels"])
    return _spread(model["model"].predict(x), model["resid"])[0]


def predict(model: dict[str, Any], sample: dict[str, Any]) -> list[float]:
    try:
        p = _probabilities(model, sample)
    except Exception:
        return list(model["fallback"])
    return [float(GRID[i]) for i in np.argsort(-p)[:3]]


def score_ph(model: dict[str, Any], sample: dict[str, Any], ph: float) -> float:
    """Relative score at one pH: the spread probability at the nearest candidate.

    Lets the evaluator report pairwise accuracy as a diagnostic. It is a crude read of
    this model, which was never trained on comparisons.
    """
    p = _probabilities(model, sample)
    return float(p[int(np.argmin(np.abs(GRID - float(ph))))])
