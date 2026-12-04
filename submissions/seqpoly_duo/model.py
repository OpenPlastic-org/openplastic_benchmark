"""SeqPoly-Duo: enzyme sequence + polymer information, one architecture, two tasks.

This is the TEMPERATURE instance (the pH twin lives in submissions/ph_seqpoly_duo;
same architecture and selection protocol, task-specific constants and readout). It is
built to fuse the two information sources the task offers for every record:

  1. ENZYME SEQUENCE - the 21 shipped ESM-2 mean-pooled principal components
     (dataset features, joined upstream by enzyme_id) PLUS 23 composition descriptors
     computed directly from the raw `enzyme_sequence` (per-residue fractions, charged
     and aromatic class fractions, Kyte-Doolittle hydropathy, a pH-7 net-charge
     proxy). The composition block needs no ids and no weights, so it also covers
     rows the ESM join cannot.
  2. POLYMER - the polymer/condition categorical block, plus two engineered couplings
     between the sources, both fitted on training rows only:
       - `sp_poly_te`: a shrunk per-polymer mean-label encoding (the polymer's own
         temperature level, shrunk toward the global level by pseudo-counts);
       - `sp_pcres_*`: per-polymer centred ESM PCs - how atypical this enzyme's
         sequence is FOR ITS POLYMER (an enzyme that is sequence-wise ordinary for
         PET is not ordinary for PHB; the centre is learned per polymer).

Architecture: a bagged LightGBM L1 point regressor over [schema features | + the
engineered block], its residual distribution over the candidate grid (measured on
held-back TRAINING papers), a shrunk per-polymer kernel prior, the baseline's greedy
per-polymer label-coverage set as a soft distribution (the polymer's three experiments,
best first, shrunk toward the global cover for rare polymers), and a pair-trained
utility u(features, t) learned from the benchmark's within-setting temperature
comparisons (both orderings, comparison_weight as sample weight). The four
probability components are blended over the 8-point grid and the top-3 candidates
are returned.

AUTONOMOUS SELECTION - TRAINING-ONLY VALIDATION, BY CONSTRUCTION
  Everything selectable is selected inside train() on TRAINING papers, never on
  anything the evaluator holds out:
    - architecture/hyperparameters: a small fixed grid (regressor shape x with/without
      the engineered block; 6 configs) scored on a 25% paper-level holdback of the
      training fold, ranking each config by the OFFICIAL score of its top-3
      recommendation (the protocol's own micro/macro blend, replicated from the
      frozen weights in benchmark/config.yaml);
    - component blend weights: a fixed candidate list (with and without the coverage
      component) scored on the same holdback, components trained on the remaining 75%
      of papers;
    - the regressor's residual spread: calibrated on a further 30% paper holdback.
  The winning configuration and weights are frozen into the returned model, and the
  final components are refitted on ALL training rows.

Leakage rules obeyed: encoders (category levels, polymer target encoding, polymer PC
centres, prior, residuals) see only the fold's training rows; the inner holdbacks are
by whole papers, never rows; no prediction-time field beyond the sample itself is
read; pairwise rows contribute only orderings and comparison weights. Deterministic:
fixed seeds, fixed candidate order, first-best wins ties.

Degenerate folds (tiny/synthetic): selection is skipped and sane defaults are used;
predict falls back to the training-label mode when a sample cannot be encoded.
"""
from __future__ import annotations

from typing import Any

import numpy as np

TASK_NAME = "temperature"
GRID = np.array([20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0])
TOLERANCE = 5.0
KERNEL_BW = 5.0          # regressor residual-spread width, degC
PRIOR_BW = 5.0           # prior smoothing width, degC
PRIOR_SHRINK_N = 3.0     # pseudo-counts shrinking a polymer prior to the global one
TE_SHRINK = 5.0          # pseudo-counts shrinking a polymer target encoding
MIN_PC_POLY = 8          # rows a polymer needs before its PC centre is trusted
CAL_FRACTION = 0.3       # regressor residual holdback (share of training papers)
INNER_FRACTION = 0.25    # config/weight selection holdback (share of training papers)
SEED = 0
MIN_PAIR_ROWS = 200
MIN_COV_POLY = 8         # rows a polymer needs before its coverage set is trusted
N_SEL_SEEDS = 3          # seeds averaged while scoring configs
N_FINAL_SEEDS = 5        # seeds averaged in the deployed regressor
MIN_SELECT_ROWS = 120    # below this, skip selection and use the defaults

# The official score's frozen structure (benchmark/config.yaml, protocol v1.0):
# 60% micro (0.30/0.15/0.15) + 40% macro (0.20/0.10/0.10) over top-1/2/3 within
# 5 degC, macro groups inclusive of their upper edge.
SCORE_W = (0.30, 0.15, 0.15, 0.20, 0.10, 0.10)
GROUPS = (("low", lambda t: t <= 30.0), ("moderate", lambda t: 30.0 < t <= 50.0),
          ("high", lambda t: 50.0 < t <= 70.0), ("very_high", lambda t: t > 70.0))

# Candidate blend weights (prior, reg, coverage, pairs); tried in order, first best
# wins. Coverage is always available; pairs is the optional last slot, dropped when the
# fold's pairwise data is too small (truncation then reads (prior, reg, coverage)).
WEIGHT_GRID = [
    # --- legacy three-component shapes (coverage = 0)
    (0.2, 0.6, 0.0, 0.2), (0.1, 0.7, 0.0, 0.2), (0.2, 0.5, 0.0, 0.3),
    (0.1, 0.6, 0.0, 0.3), (0.34, 0.33, 0.0, 0.33), (0.0, 0.8, 0.0, 0.2),
    (0.0, 0.7, 0.0, 0.3), (0.2, 0.8, 0.0, 0.0), (0.34, 0.66, 0.0, 0.0),
    (0.0, 1.0, 0.0, 0.0), (0.5, 0.5, 0.0, 0.0),
    # --- coverage-inclusive shapes
    (0.1, 0.5, 0.2, 0.2), (0.1, 0.4, 0.2, 0.3), (0.1, 0.5, 0.1, 0.3),
    (0.2, 0.4, 0.2, 0.2), (0.0, 0.5, 0.2, 0.3), (0.1, 0.6, 0.2, 0.1),
    (0.0, 0.4, 0.3, 0.3), (0.1, 0.3, 0.2, 0.4), (0.0, 0.5, 0.3, 0.2),
    (0.1, 0.4, 0.3, 0.2), (0.0, 0.6, 0.2, 0.2), (0.0, 0.4, 0.2, 0.4),
    (0.0, 0.3, 0.3, 0.4), (0.1, 0.5, 0.3, 0.1), (0.2, 0.3, 0.3, 0.2),
]
DEFAULT_WEIGHTS = (0.0, 0.8, 0.0, 0.2)

# Configuration grid: LightGBM shape x engineered-feature block. The winner is picked
# per fold on held-back training papers.
CONFIGS = [
    {"num_leaves": 15, "n_estimators": 300, "learning_rate": 0.03,
     "min_child_samples": 10, "engineered": False},
    {"num_leaves": 15, "n_estimators": 300, "learning_rate": 0.03,
     "min_child_samples": 10, "engineered": True},
    {"num_leaves": 31, "n_estimators": 400, "learning_rate": 0.05,
     "min_child_samples": 10, "engineered": False},
    {"num_leaves": 31, "n_estimators": 400, "learning_rate": 0.05,
     "min_child_samples": 10, "engineered": True},
    {"num_leaves": 63, "n_estimators": 500, "learning_rate": 0.05,
     "min_child_samples": 20, "engineered": True},
    {"num_leaves": 63, "n_estimators": 500, "learning_rate": 0.03,
     "min_child_samples": 20, "engineered": True},
]
DEFAULT_CONFIG = CONFIGS[3]

LGB_PAIR_PARAMS = dict(objective="binary", n_estimators=300, learning_rate=0.05,
                       num_leaves=15, min_child_samples=10, subsample=0.8,
                       subsample_freq=1, colsample_bytree=0.8, verbose=-1,
                       random_state=SEED)
PAIR_TEMP_SCALE = 5.0    # softmax temperature over grid utilities


# ------------------------------------------------------- sequence composition block
_AA = "ACDEFGHIKLMNPQRSTVWY"
_KD = dict(A=1.8, R=-4.5, N=-3.5, D=-3.5, C=2.5, Q=-3.5, E=-3.5, G=-0.4, H=-3.2,
           I=4.5, L=3.8, K=-3.9, M=1.9, F=2.8, P=-1.6, S=-0.8, T=-0.7, W=-0.9,
           Y=-1.3, V=4.2)
N_COMP = len(_AA) + 3    # 20 fractions + gravy + net-charge proxy + sulfur fraction
MIN_SEQ_LEN = 30


def _composition(seq: Any) -> list[float]:
    """Pure-numpy composition descriptors of one sequence (NaN when unusable)."""
    if not seq or not isinstance(seq, str):
        return [float("nan")] * N_COMP
    s = [c for c in seq.upper() if c in _AA]
    n = len(s)
    if n < MIN_SEQ_LEN:
        return [float("nan")] * N_COMP
    counts = {a: 0 for a in _AA}
    kd = 0.0
    for c in s:
        counts[c] += 1
        kd += _KD[c]
    fr = [counts[a] / n for a in _AA]
    gravy = kd / n
    charge = (counts["K"] + counts["R"] + 0.1 * counts["H"]
              - counts["D"] - counts["E"]) / n
    sulfur = (counts["C"] + counts["M"]) / n
    return fr + [gravy, charge, sulfur]


COMP_NAMES = [f"sp_aa_{a}" for a in _AA] + ["sp_gravy", "sp_charge7", "sp_sulfur"]


# ---------------------------------------------------------------- shared encoding
def _feature_names(records: list[dict[str, Any]]) -> list[str]:
    names: set[str] = set()
    for r in records:
        names.update(r.get("features", {}) or {})
    return sorted(names)


def _is_categorical(records: list[dict[str, Any]], name: str) -> bool:
    for r in records:
        v = (r.get("features", {}) or {}).get(name)
        if v is not None:
            return isinstance(v, str)
    return False


def _polymer_of(r: dict[str, Any]) -> str:
    p = r.get("polymer") or r.get("plastic")
    return str(p) if p else "<none>"


class _Engineered:
    """Training-fitted encoders for the sequence x polymer block.

    Everything here is computed from the rows train() received; a prediction-time
    sample only ever passes through these frozen encoders.
    """

    def __init__(self, rows: list[dict[str, Any]], use: bool):
        self.use = use
        self.pc_names: list[str] = []
        self.pc_global: dict[str, float] = {}
        self.pc_center: dict[str, dict[str, float]] = {}
        self.te: dict[str, float] = {}
        self.te_global = float("nan")
        self.poly_counts: dict[str, int] = {}
        if not use:
            return
        ys = [r.get("best_temperature") for r in rows if r.get("best_temperature") is not None]
        self.te_global = float(np.mean(ys)) if ys else float("nan")

        # per-polymer label encoding, shrunk to the global mean
        by_poly: dict[str, list[float]] = {}
        for r in rows:
            y = r.get("best_temperature")
            if y is None:
                continue
            by_poly.setdefault(_polymer_of(r), []).append(float(y))
        for p, v in by_poly.items():
            self.te[p] = (len(v) * float(np.mean(v)) + TE_SHRINK * self.te_global) \
                / (len(v) + TE_SHRINK)
            self.poly_counts[p] = len(v)

        # per-polymer ESM-PC centres (and global centres for everything else)
        pcs = sorted(n for n in _feature_names(rows) if n.startswith("esm_pc"))
        self.pc_names = pcs
        vals: dict[str, list[float]] = {n: [] for n in pcs}
        for r in rows:
            f = r.get("features", {}) or {}
            for n in pcs:
                v = f.get(n)
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    vals[n].append(float(v))
        self.pc_global = {n: (float(np.mean(v)) if v else float("nan"))
                          for n, v in vals.items()}
        for p, rs in by_poly.items():
            if len(rs) < MIN_PC_POLY:
                continue
            pv: dict[str, list[float]] = {n: [] for n in pcs}
            for r in rows:
                if _polymer_of(r) != p:
                    continue
                f = r.get("features", {}) or {}
                for n in pcs:
                    v = f.get(n)
                    if isinstance(v, (int, float)) and not isinstance(v, bool):
                        pv[n].append(float(v))
            self.pc_center[p] = {n: (float(np.mean(v)) if v else float("nan"))
                                 for n, v in pv.items()}

    def columns(self, r: dict[str, Any]) -> list[float]:
        if not self.use:
            return []
        poly = _polymer_of(r)
        comp = _composition(r.get("enzyme_sequence"))
        f = r.get("features", {}) or {}
        pc_res = []
        for n in self.pc_names:
            v = f.get(n)
            v = float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) \
                else float("nan")
            centre = self.pc_center.get(poly, {}).get(n)
            if centre is None or centre != centre:      # unseen/rare polymer -> global
                centre = self.pc_global.get(n, float("nan"))
            pc_res.append(v - centre if v == v and centre == centre else float("nan"))
        te = self.te.get(poly, self.te_global)
        out = comp + pc_res + [te]
        return [float(x) if x == x else float("nan") for x in out]

    @property
    def n_columns(self) -> int:
        return (N_COMP + len(self.pc_names) + 1) if self.use else 0

    @property
    def column_names(self) -> list[str]:
        if not self.use:
            return []
        return COMP_NAMES + [f"sp_pcres_{n}" for n in self.pc_names] + ["sp_poly_te"]


def _encode(records: list[dict[str, Any]], names: list[str],
            cat_levels: dict[str, dict[str, int]],
            eng: _Engineered | None = None) -> np.ndarray:
    base = np.full((len(records), len(names)), np.nan, dtype=float)
    for i, r in enumerate(records):
        feats = r.get("features", {}) or {}
        for j, name in enumerate(names):
            v = feats.get(name)
            if v is None:
                continue
            if name in cat_levels:
                code = cat_levels[name].get(str(v))      # unseen category -> missing
                if code is not None:
                    base[i, j] = code
            elif isinstance(v, (int, float)) and not isinstance(v, bool):
                base[i, j] = float(v)
    if eng is not None and eng.n_columns:
        extra = np.asarray([eng.columns(r) for r in records], dtype=float)
        return np.hstack([base, extra])
    return base


def _levels(records: list[dict[str, Any]], names: list[str]) -> tuple[list[str], dict]:
    cat_names = [n for n in names if _is_categorical(records, n)]
    cat_levels = {
        n: {v: i for i, v in enumerate(sorted({
            str(r["features"][n]) for r in records
            if (r.get("features", {}) or {}).get(n) is not None}))}
        for n in cat_names
    }
    return cat_names, cat_levels


def _lgb_params(cfg: dict[str, Any]) -> dict[str, Any]:
    return dict(objective="l1", n_estimators=cfg["n_estimators"],
                learning_rate=cfg["learning_rate"], num_leaves=cfg["num_leaves"],
                min_child_samples=cfg["min_child_samples"], subsample=0.8,
                subsample_freq=1, colsample_bytree=0.8, verbose=-1,
                random_state=SEED)


# ------------------------------------------------------------------- regressor
def _train_reg(rows: list[dict[str, Any]], names: list[str], cat_names: list[str],
               cat_levels: dict, eng: _Engineered, cfg: dict[str, Any],
               n_seeds: int) -> tuple[list[Any], np.ndarray]:
    """Bagged point regressor + grid-consistent residuals from held-back papers."""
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

    cat_idx = [names.index(n) for n in cat_names]
    inner = lgb.LGBMRegressor(**_lgb_params(cfg))
    inner.fit(_encode(proper, names, cat_levels, eng), np.array(
        [float(r["best_temperature"]) for r in proper]), categorical_feature=cat_idx)

    y_cal = np.array([float(r["best_temperature"]) for r in cal])
    snapped = np.clip(np.round(y_cal / 10.0) * 10.0, GRID[0], GRID[-1])
    resid = snapped - inner.predict(_encode(cal, names, cat_levels, eng))

    final: list[Any] = []
    y_all = np.array([float(r["best_temperature"]) for r in rows])
    for s in range(n_seeds):
        params = _lgb_params(cfg)
        params["random_state"] = SEED + 100 + s
        m = lgb.LGBMRegressor(**params)
        m.fit(_encode(rows, names, cat_levels, eng), y_all, categorical_feature=cat_idx)
        final.append(m)
    return final, resid


def _point(final: list[Any], X: np.ndarray) -> np.ndarray:
    return np.mean([m.predict(X) for m in final], axis=0)


def _spread_probs(final: list[Any], resid: np.ndarray, X: np.ndarray) -> np.ndarray:
    d = GRID[None, :] - _point(final, X)[:, None]
    w = np.exp(-0.5 * ((d[:, :, None] - resid[None, None, :]) / KERNEL_BW) ** 2)
    p = w.mean(axis=2)
    return p / p.sum(axis=1, keepdims=True)


# ------------------------------------------------------------------------- prior
def _prior_distribution(targets: np.ndarray) -> np.ndarray:
    d = GRID[None, :] - targets[:, None]
    w = np.exp(-0.5 * (d / PRIOR_BW) ** 2).sum(axis=0)
    p = w + 1e-3
    return p / p.sum()


def _prior_model(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_poly: dict[str, list[float]] = {}
    everything: list[float] = []
    for r in rows:
        t = r.get("best_temperature")
        if t is None:
            continue
        everything.append(float(t))
        by_poly.setdefault(_polymer_of(r), []).append(float(t))
    glob = _prior_distribution(np.array(everything))
    return {"global": glob, "polymers": {p: _prior_distribution(np.array(v))
                                         for p, v in by_poly.items()},
            "counts": {p: len(v) for p, v in by_poly.items()}}


def _prior_probs(prior: dict[str, Any], polys: list[str]) -> np.ndarray:
    out = np.zeros((len(polys), len(GRID)))
    for i, poly in enumerate(polys):
        p = prior["polymers"].get(poly)
        if p is None:
            out[i] = prior["global"]
            continue
        n = prior["counts"].get(poly, 0)
        out[i] = (n * p + PRIOR_SHRINK_N * prior["global"]) / (n + PRIOR_SHRINK_N)
    return out


# ---------------------------------------------------------------------- coverage
COV_STEP_W = (0.5, 0.3, 0.2)   # mass per greedy step: best pick first


def _greedy_cover_idx(targets: np.ndarray) -> list[int]:
    """The baseline's greedy cover: 3 grid points covering the most labels."""
    remaining = [float(t) for t in targets]
    chosen: list[int] = []
    for _ in range(3):
        best, best_hits = None, -1
        for j in range(len(GRID)):
            if j in chosen:
                continue
            hits = sum(1 for t in remaining if abs(GRID[j] - t) <= TOLERANCE)
            if hits > best_hits:                 # ties keep the lower grid index
                best, best_hits = j, hits
        if best is None or best_hits <= 0:
            break
        chosen.append(best)
        remaining = [t for t in remaining if abs(GRID[best] - t) > TOLERANCE]
    for j in range(len(GRID)):                   # pad degenerate folds
        if len(chosen) == 3:
            break
        if j not in chosen:
            chosen.append(j)
    return chosen[:3]


def _cov_distribution(targets: np.ndarray) -> np.ndarray:
    p = np.zeros(len(GRID))
    for w, j in zip(COV_STEP_W, _greedy_cover_idx(targets)):
        p[j] += w
    return p / p.sum()


def _coverage_model(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_poly: dict[str, list[float]] = {}
    everything: list[float] = []
    for r in rows:
        t = r.get("best_temperature")
        if t is None:
            continue
        everything.append(float(t))
        by_poly.setdefault(_polymer_of(r), []).append(float(t))
    glob = (_cov_distribution(np.array(everything)) if everything
            else np.full(len(GRID), 1.0 / len(GRID)))
    return {"global": glob,
            "polymers": {p: _cov_distribution(np.array(v))
                         for p, v in by_poly.items() if len(v) >= MIN_COV_POLY},
            "counts": {p: len(v) for p, v in by_poly.items()}}


def _coverage_probs(cov: dict[str, Any], polys: list[str]) -> np.ndarray:
    out = np.zeros((len(polys), len(GRID)))
    for i, poly in enumerate(polys):
        p = cov["polymers"].get(poly)
        if p is None:
            out[i] = cov["global"]
            continue
        n = cov["counts"].get(poly, 0)
        out[i] = (n * p + PRIOR_SHRINK_N * cov["global"]) / (n + PRIOR_SHRINK_N)
    return out


# ----------------------------------------------------------------------- pairs
def _train_pairs(pairs: list[dict[str, Any]], names: list[str], cat_names: list[str],
                 cat_levels: dict, eng: _Engineered):
    """u(features, t) from within-setting comparisons; None when untrustworthy."""
    import lightgbm as lgb

    usable = [p for p in pairs
              if p.get("temperature_1") is not None
              and p.get("temperature_2") is not None
              and p.get("preferred") in (1, 2)]
    if len(usable) < MIN_PAIR_ROWS:
        return None

    rows_X, rows_t, rows_y, rows_w = [], [], [], []
    for p in usable:
        t1, t2 = float(p["temperature_1"]), float(p["temperature_2"])
        w = float(p.get("comparison_weight") or 1.0)
        for t, y in ((t1, 1.0 if int(p["preferred"]) == 1 else 0.0),
                     (t2, 1.0 if int(p["preferred"]) == 2 else 0.0)):
            rows_X.append(p)
            rows_t.append(t)
            rows_y.append(y)
            rows_w.append(w)

    X = _encode(rows_X, names, cat_levels, eng)
    cand = np.asarray(rows_t)[:, None]
    X = np.hstack([X, cand / 100.0])            # candidate temperature, rescaled
    y = np.array(rows_y)
    w = np.array(rows_w)
    clf = lgb.LGBMClassifier(**LGB_PAIR_PARAMS)
    clf.fit(X, y, sample_weight=w,
            categorical_feature=[names.index(n) for n in cat_names])
    return clf


def _pairs_probs(clf, samples: list[dict[str, Any]], names: list[str],
                 cat_levels: dict, eng: _Engineered) -> np.ndarray:
    X = _encode([s for s in samples for _ in range(len(GRID))], names, cat_levels, eng)
    cand = np.tile(GRID, len(samples))[:, None] / 100.0
    X = np.hstack([X, cand])
    u = clf.predict_proba(X)[:, 1].reshape(len(samples), len(GRID))
    u = u - u.max(axis=1, keepdims=True)
    e = np.exp((u - u.mean(axis=1, keepdims=True)) / PAIR_TEMP_SCALE)
    return e / e.sum(axis=1, keepdims=True)


# ----------------------------------------------------------- selection machinery
def _paper_split(rows: list[dict[str, Any]], fraction: float,
                 salt: int) -> tuple[set, set]:
    papers = sorted({r["paper_id"] for r in rows})
    rng = np.random.default_rng(SEED + salt)
    rng.shuffle(papers)
    k = max(1, int(round(len(papers) * fraction)))
    return set(papers[:k]), set(papers[k:])


def _group_of(t: float) -> int:
    for i, (_, pred) in enumerate(GROUPS):
        if pred(float(t)):
            return i
    return len(GROUPS) - 1


def _top3_of_point(point: float) -> list[int]:
    order = sorted(range(len(GRID)), key=lambda j: (abs(GRID[j] - point), GRID[j]))
    return order[:3]


def _official_score(y: np.ndarray, picks: list[list[int]]) -> float:
    """The frozen protocol score: 0.6 micro + 0.4 macro over top-1/2/3 within 5 degC."""
    hits = np.zeros((len(y), 3), dtype=bool)
    for i, row in enumerate(picks):
        for k, j in enumerate(row):
            if abs(GRID[j] - y[i]) <= TOLERANCE:
                hits[i, k:] = True
                break
    micro = [float(hits[:, k].mean()) for k in range(3)]
    gi = np.array([_group_of(t) for t in y])
    per_group = []
    for g in range(len(GROUPS)):
        sel = gi == g
        if sel.any():
            per_group.append([float(hits[sel, k].mean()) for k in range(3)])
    macro_mean = (np.mean(per_group, axis=0) if per_group
                  else np.zeros(3))
    return float(SCORE_W[0] * micro[0] + SCORE_W[1] * micro[1] + SCORE_W[2] * micro[2]
                 + SCORE_W[3] * macro_mean[0] + SCORE_W[4] * macro_mean[1]
                 + SCORE_W[5] * macro_mean[2])


# ------------------------------------------------------------------------ train
def train(optimal_data: list[dict[str, Any]],
          pairwise_data: list[dict[str, Any]]) -> dict[str, Any]:
    rows = [r for r in optimal_data if r.get("best_temperature") is not None]
    names = _feature_names(rows + list(pairwise_data))
    cat_names, cat_levels = _levels(rows + list(pairwise_data), names)
    y_all = np.array([float(r["best_temperature"]) for r in rows])

    # ---- inner holdback by whole papers: configuration and blend-weight selection
    val_papers, proper_papers = _paper_split(rows, INNER_FRACTION, salt=1)
    tr_rows = [r for r in rows if r["paper_id"] not in val_papers]
    val_rows = [r for r in rows if r["paper_id"] in val_papers]
    selectable = (len(val_rows) >= 40 and len(tr_rows) >= MIN_SELECT_ROWS)

    best_cfg: dict[str, Any] = dict(DEFAULT_CONFIG)
    best_cfg_score = -1.0
    if selectable:
        for cfg in CONFIGS:
            eng = _Engineered(tr_rows, cfg["engineered"])
            try:
                reg, _ = _train_reg(tr_rows, names, cat_names, cat_levels, eng, cfg,
                                    N_SEL_SEEDS)
                pts = _point(reg, _encode(val_rows, names, cat_levels, eng))
                picks = [_top3_of_point(p) for p in pts]
                sc = _official_score(np.array([float(r["best_temperature"])
                                               for r in val_rows]), picks)
            except Exception:
                continue
            if sc > best_cfg_score:
                best_cfg, best_cfg_score = dict(cfg), sc

    eng_final = _Engineered(rows, best_cfg["engineered"])

    # ---- blend weights on the inner holdback, components trained on proper papers
    best_w, best_w_score = DEFAULT_WEIGHTS, -1.0
    if selectable:
        try:
            prior_tr = _prior_model(tr_rows)
            cov_tr = _coverage_model(tr_rows)
            reg_tr, resid_tr = _train_reg(tr_rows, names, cat_names, cat_levels,
                                          eng_final, best_cfg, N_FINAL_SEEDS)
            pairs_tr = _train_pairs(pairwise_data, names, cat_names, cat_levels,
                                    eng_final)
            comps = [_prior_probs(prior_tr, [_polymer_of(r) for r in val_rows]),
                     _spread_probs(reg_tr, resid_tr,
                                   _encode(val_rows, names, cat_levels, eng_final)),
                     _coverage_probs(cov_tr, [_polymer_of(r) for r in val_rows])]
            if pairs_tr is not None:
                comps.append(_pairs_probs(pairs_tr, val_rows, names, cat_levels,
                                          eng_final))
            y_val = np.array([float(r["best_temperature"]) for r in val_rows])
            cands = [w for w in WEIGHT_GRID if sum(1 for c in w if c > 0) <= len(comps)]
            for w in cands:
                wv = np.array(w[:len(comps)])
                if wv.sum() <= 0:
                    continue
                wv = wv / wv.sum()
                p = np.sum([wi * ci for wi, ci in zip(wv, comps)], axis=0)
                picks = [sorted(range(len(GRID)),
                                key=lambda j: (-p[i][j], GRID[j]))[:3]
                         for i in range(len(y_val))]
                sc = _official_score(y_val, picks)
                if sc > best_w_score:
                    best_w, best_w_score = w, sc
        except Exception:
            best_w = DEFAULT_WEIGHTS

    # ---- final components on ALL training rows; the selected choices stay frozen
    prior = _prior_model(rows)
    cov = _coverage_model(rows)
    reg, resid = _train_reg(rows, names, cat_names, cat_levels, eng_final,
                            best_cfg, N_FINAL_SEEDS)
    pairs = _train_pairs(pairwise_data, names, cat_names, cat_levels, eng_final)

    return {"names": names, "cat_levels": cat_levels, "eng": eng_final,
            "cfg": best_cfg, "config_score": round(best_cfg_score, 4),
            "weights": best_w, "weight_score": round(max(best_w_score, 0.0), 4),
            "prior": prior, "cov": cov, "reg": reg, "resid": resid, "pairs": pairs,
            "fallback": _fallback(rows)}


def _fallback(rows: list[dict[str, Any]]) -> list[float]:
    counts = [0] * len(GRID)
    for r in rows:
        t = r.get("best_temperature")
        if t is None:
            continue
        counts[int(np.argmin(np.abs(GRID - float(t))))] += 1
    order = sorted(range(len(GRID)), key=lambda j: (-counts[j], GRID[j]))
    return [float(GRID[j]) for j in order[:3]]


# ----------------------------------------------------------------------- predict
def _blended(model: dict[str, Any], sample: dict[str, Any]) -> np.ndarray | None:
    wp, wr, wcov, wc = model["weights"]
    try:
        poly = _polymer_of(sample)
        comps = [_prior_probs(model["prior"], [poly])[0],
                 _coverage_probs(model["cov"], [poly])[0]]
        x = _encode([sample], model["names"], model["cat_levels"], model["eng"])
        comps.insert(1, _spread_probs(model["reg"], model["resid"], x)[0])
        if model["pairs"] is not None and wc > 0:
            comps.append(_pairs_probs(model["pairs"], [sample], model["names"],
                                      model["cat_levels"], model["eng"])[0])
        wv = np.array([wp, wr, wcov, wc][:len(comps)])
        if wv.sum() <= 0:
            return None
        wv = wv / wv.sum()
        return (wv[:, None] * np.array(comps)).sum(axis=0)
    except Exception:
        return None


def predict(model: dict[str, Any], sample: dict[str, Any]) -> list[float]:
    """Return the three grid temperatures with the highest blended probability."""
    p = _blended(model, sample)
    if p is None or not np.isfinite(p).all():
        return list(model["fallback"])
    order = sorted(range(len(GRID)), key=lambda j: (-p[j], GRID[j]))[:3]
    return [float(GRID[j]) for j in order]


def score_temperature(model: dict[str, Any], sample: dict[str, Any],
                      t: float) -> float:
    """Optional pairwise diagnostic: blended probability the model assigns to t."""
    p = _blended(model, sample)
    if p is None or not np.isfinite(p).all():
        return 0.0
    j = int(np.argmin(np.abs(GRID - float(t))))
    return float(p[j])
