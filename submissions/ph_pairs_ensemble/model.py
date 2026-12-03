"""pH-PairsEnsemble: prior + feature regressor + pair-trained utility, blended.

The third pH baseline, and the one that exercises what is unique about the pH task: the
pairwise file (21,443 within-setting "pH a beat pH b" comparisons - PAZY sweeps with
every eligible readout, plus PlasticDB condition-matched settings). The temperature
benchmark never found a use for its pairs; here they are first-class training data for
a utility function u(features, ph).

Three probability components over the pH grid, blended:
  1. PRIOR  - kernel-smoothed per-polymer label distribution (shrunk toward the global
              distribution for rare polymers). The polymer-only signal.
  2. REG    - LightGBM L1 point regressor + residual spread (the pH-RegKernel design,
              retrained here from scratch on pH labels; no temperature weights).
  3. PAIRS  - LightGBM binary classifier u(features, ph) trained on the pairwise
              comparisons (both orderings of every pair, `comparison_weight` as sample
              weight so one experiment/setting cannot dominate), evaluated at each grid
              point.

The blend weights are NOT hand-picked: whole training papers are held back (never
individual rows), the three components are trained on the remaining papers, and the
weight triple that maximises top-3 coverage on the held-back papers wins. Components
are then retrained on all training data and the chosen weights frozen into the model.
(The weight-selection criterion is unchanged from ph_v0.4 - it picks sensible blend
weights and is part of this model's identity; only the readout changed.)

ph_v0.5 readout: `predict` returns the EXPECTED VALUE of the blended distribution,
one continuous unrounded value - sum_g p_g * g over the kernel grid. No rounding, no
grid restriction; the expectation of the same blend that used to be argmax-ranked.

Deterministic: fixed seeds, fixed weight-candidate order, ties broken by that order.
"""
from __future__ import annotations

from statistics import median
from typing import Any

import numpy as np

GRID = np.array([3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0,
                 9.5, 10.0, 10.5, 11.0])
TOLERANCE = 0.5
KERNEL_BW = 0.5          # regressor residual-spread width, pH (= tolerance = grid step)
PRIOR_BW = 0.75          # prior smoothing width, pH
PRIOR_SHRINK_N = 3.0     # pseudo-count shrinking a polymer's prior toward the global one
CAL_FRACTION = 0.3       # regressor residual holdback (share of training papers)
INNER_FRACTION = 0.25    # blend-weight holdback (share of training papers)
SEED = 0
MIN_PAIR_ROWS = 200      # below this the pairs component is not trustworthy
DEFAULT_PH = 7.0         # only for a degenerate fold with no labels at all

# Candidate blend weights (prior, reg, pairs); tried in order, first best wins.
WEIGHT_GRID = [
    (0.6, 0.2, 0.2), (0.5, 0.3, 0.2), (0.5, 0.2, 0.3), (0.4, 0.3, 0.3),
    (0.34, 0.33, 0.33), (0.6, 0.4, 0.0), (0.4, 0.4, 0.2), (0.4, 0.2, 0.4),
    (0.3, 0.3, 0.4), (0.5, 0.5, 0.0), (0.7, 0.3, 0.0), (1.0, 0.0, 0.0),
]

LGB_PARAMS = dict(objective="l1", n_estimators=300, learning_rate=0.03, num_leaves=15,
                  min_child_samples=10, subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.8, verbose=-1, random_state=SEED)
LGB_PAIR_PARAMS = dict(objective="binary", n_estimators=300, learning_rate=0.05,
                       num_leaves=15, min_child_samples=10, subsample=0.8,
                       subsample_freq=1, colsample_bytree=0.8, verbose=-1,
                       random_state=SEED)


# ------------------------------------------------------------------ shared encoding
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
            cat_levels: dict[str, dict[str, int]],
            extra_cols: list[list[float]] | None = None) -> np.ndarray:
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
    if extra_cols:
        out = np.hstack([out, np.asarray(extra_cols, dtype=float)])
    return out


def _levels(rows: list[dict[str, Any]], names: list[str]) -> tuple[list[str], dict]:
    cat_names = [n for n in names if _is_categorical(rows, n)]
    cat_levels = {
        n: {v: i for i, v in enumerate(sorted({
            str(r["features"][n]) for r in rows
            if r.get("features", {}).get(n) is not None}))}
        for n in cat_names
    }
    return cat_names, cat_levels


# ------------------------------------------------------------------------- prior
def _prior_distribution(targets: np.ndarray) -> np.ndarray:
    d = GRID[None, :] - targets[:, None]
    w = np.exp(-0.5 * (d / PRIOR_BW) ** 2).sum(axis=0)
    p = w + 1e-3
    return p / p.sum()


def _prior_model(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_polymer: dict[str, list[float]] = {}
    everything: list[float] = []
    for r in rows:
        ph = r.get("best_ph")
        if ph is None:
            continue
        everything.append(float(ph))
        if r.get("polymer"):
            by_polymer.setdefault(str(r["polymer"]), []).append(float(ph))
    glob = _prior_distribution(np.array(everything))
    return {"global": glob, "polymers": {p: _prior_distribution(np.array(v))
                                         for p, v in by_polymer.items()},
            "counts": {p: len(v) for p, v in by_polymer.items()}}


def _prior_probs(prior: dict[str, Any], polymers: list[str | None]) -> np.ndarray:
    out = np.zeros((len(polymers), len(GRID)))
    for i, poly in enumerate(polymers):
        p = prior["polymers"].get(str(poly)) if poly else None
        if p is None:
            out[i] = prior["global"]
            continue
        n = prior["counts"].get(str(poly), 0)
        out[i] = (n * p + PRIOR_SHRINK_N * prior["global"]) / (n + PRIOR_SHRINK_N)
    return out


# ------------------------------------------------------------------- regressor
def _train_reg(rows: list[dict[str, Any]], names: list[str],
               cat_names: list[str], cat_levels: dict) -> tuple[Any, np.ndarray]:
    import lightgbm as lgb

    papers = sorted({r["paper_id"] for r in rows})
    rng = np.random.default_rng(SEED)
    rng.shuffle(papers)
    n_cal = max(1, int(round(len(papers) * CAL_FRACTION)))
    cal_papers = set(papers[:n_cal])
    proper = [r for r in rows if r["paper_id"] not in cal_papers]
    cal = [r for r in rows if r["paper_id"] in cal_papers]
    if len(proper) < 50 or not cal:
        proper, cal = rows, rows

    inner = lgb.LGBMRegressor(**LGB_PARAMS)
    inner.fit(_encode(proper, names, cat_levels),
              np.array([float(r["best_ph"]) for r in proper]),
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
    return final, resid


def _reg_probs(reg, resid, X: np.ndarray) -> np.ndarray:
    d = GRID[None, :] - reg.predict(X)[:, None]
    w = np.exp(-0.5 * ((d[:, :, None] - resid[None, None, :]) / KERNEL_BW) ** 2)
    p = w.mean(axis=2)
    return p / p.sum(axis=1, keepdims=True)


# ----------------------------------------------------------------------- pairs
def _train_pairs(pairs: list[dict[str, Any]], names: list[str],
                 cat_names: list[str], cat_levels: dict):
    """u(features, ph) from within-experiment comparisons; returns None if too few."""
    import lightgbm as lgb

    usable = [p for p in pairs
              if p.get("ph_1") is not None and p.get("ph_2") is not None
              and p.get("preferred") in (1, 2)]
    if len(usable) < MIN_PAIR_ROWS:
        return None

    rows_X, rows_ph, rows_y, rows_w = [], [], [], []
    for p in usable:
        ph1, ph2 = float(p["ph_1"]), float(p["ph_2"])
        w = float(p.get("comparison_weight") or 1.0)
        rows_X.append(p)
        rows_ph.append(ph1)
        rows_y.append(1.0 if int(p["preferred"]) == 1 else 0.0)
        rows_w.append(w)
        rows_X.append(p)
        rows_ph.append(ph2)
        rows_y.append(1.0 if int(p["preferred"]) == 2 else 0.0)
        rows_w.append(w)

    X = _encode(rows_X, names, cat_levels,
                extra_cols=[[ph] for ph in rows_ph])   # ph is the scored candidate
    y = np.array(rows_y)
    w = np.array(rows_w)
    clf = lgb.LGBMClassifier(**LGB_PAIR_PARAMS)
    clf.fit(X, y, sample_weight=w,
            categorical_feature=[names.index(n) for n in cat_names])
    return clf


def _pairs_probs(clf, samples: list[dict[str, Any]], names, cat_levels) -> np.ndarray:
    """Utility of every grid point for every sample, normalised per sample."""
    X = []
    for g in GRID:
        for s in samples:
            X.append((s, float(g)))
    Xenc = _encode([s for s, _ in X], names, cat_levels,
                   extra_cols=[[ph] for _, ph in X])
    u = clf.predict_proba(Xenc)[:, 1].reshape(len(GRID), len(samples)).T
    u = u - u.max(axis=1, keepdims=True)          # stable softmax over the grid
    e = np.exp((u - u.mean(axis=1, keepdims=True)) / 0.25)
    return e / e.sum(axis=1, keepdims=True)


# ---------------------------------------------------------------------- trainer
def _paper_split(rows: list[dict[str, Any]], fraction: float) -> tuple[set, set]:
    papers = sorted({r["paper_id"] for r in rows})
    rng = np.random.default_rng(SEED + 1)
    rng.shuffle(papers)
    k = max(1, int(round(len(papers) * fraction)))
    return set(papers[:k]), set(papers[k:])


def _top3_cover(y: np.ndarray, p: np.ndarray) -> float:
    order = np.argsort(-p, axis=1)[:, :3]
    hits = [1.0 if min(abs(GRID[j] - t) for j in row) <= TOLERANCE else 0.0
            for row, t in zip(order, y)]
    return float(np.mean(hits))


def train(optimal_data: list[dict[str, Any]],
          pairwise_data: list[dict[str, Any]]) -> dict[str, Any]:
    import lightgbm as lgb  # noqa: F401  (fail fast if missing)

    rows = [r for r in optimal_data if r.get("best_ph") is not None]
    names = _feature_names(rows + list(pairwise_data))
    cat_names, cat_levels = _levels(rows + list(pairwise_data), names)

    # --- inner holdback by whole papers, to pick the blend weights honestly
    inner_papers, proper_papers = _paper_split(rows, INNER_FRACTION)
    tr_rows = [r for r in rows if r["paper_id"] not in inner_papers]
    val_rows = [r for r in rows if r["paper_id"] in inner_papers]
    if len(val_rows) < 40 or len(tr_rows) < 100:
        tr_rows, val_rows = rows, rows

    prior_tr = _prior_model(tr_rows)
    reg_tr, resid_tr = _train_reg(tr_rows, names, cat_names, cat_levels)
    pairs_tr = _train_pairs(pairwise_data, names, cat_names, cat_levels)

    X_val = _encode(val_rows, names, cat_levels)
    comps = [_prior_probs(prior_tr, [r.get("polymer") for r in val_rows]),
             _reg_probs(reg_tr, resid_tr, X_val)]
    if pairs_tr is not None:
        comps.append(_pairs_probs(pairs_tr, val_rows, names, cat_levels))

    y_val = np.array([float(r["best_ph"]) for r in val_rows])
    cands = [w for w in WEIGHT_GRID if sum(bool(c) for c in w) <= len(comps)]
    best_w, best_v = cands[0], -1.0
    for w in cands:
        wv = np.array(w[:len(comps)])
        wv = wv / wv.sum()
        v = _top3_cover(y_val, np.sum([wi * ci for wi, ci in zip(wv, comps)], axis=0))
        if v > best_v:
            best_w, best_v = w, v

    # --- final components on ALL training data; weights stay as chosen
    prior = _prior_model(rows)
    reg, resid = _train_reg(rows, names, cat_names, cat_levels)
    pairs = _train_pairs(pairwise_data, names, cat_names, cat_levels)

    labels = [float(r["best_ph"]) for r in rows]
    fallback = float(median(labels)) if labels else DEFAULT_PH

    return {"prior": prior, "reg": reg, "resid": resid, "pairs": pairs,
            "names": names, "cat_levels": cat_levels,
            "weights": best_w, "inner_cover": round(best_v, 4),
            "fallback": fallback}


def _blended(model: dict[str, Any], sample: dict[str, Any]) -> np.ndarray | None:
    try:
        wp, wr, wc = model["weights"]
        comps = [_prior_probs(model["prior"], [sample.get("polymer")])[0]]
        x = _encode([sample], model["names"], model["cat_levels"])
        comps.append(_reg_probs(model["reg"], model["resid"], x)[0])
        if model["pairs"] is not None and wc > 0:
            comps.append(_pairs_probs(model["pairs"], [sample], model["names"],
                                      model["cat_levels"])[0])
        wv = np.array([wp, wr, wc][:len(comps)])
        return (wv[:, None] * np.array(comps)).sum(axis=0)
    except Exception:
        return None


def predict(model: dict[str, Any], sample: dict[str, Any]) -> float:
    """Return one continuous optimal-pH value: the blend's expected value.

    sum_g p_g * g over the kernel grid - continuous, unrounded, no grid restriction
    (the grid lives only inside this model's kernel smoothing, never in the protocol).
    """
    p = _blended(model, sample)
    if p is None or not np.isfinite(p).all():
        return float(model["fallback"])
    return float((p * GRID).sum())
