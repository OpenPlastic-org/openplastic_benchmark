"""Model families compared under the leakage-free inner-CV harness.

Every fit sees inner-training data only (paper-disjoint from inner-validation).
PAZy records are used only when their DOI belongs to a training paper of the
current fold -- the model never learns anything about held-out papers.
"""
from __future__ import annotations

import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.experiments import common as C
from research.experiments.common import CM

SEED = 1729
LGB_BASE = dict(n_estimators=350, num_leaves=12, learning_rate=.035, reg_lambda=5.,
                min_child_samples=10, colsample_bytree=.85, random_state=SEED,
                n_jobs=1, verbosity=-1)
THRESHOLDS = np.arange(17.5, 90., 5.)
CENTERS = np.arange(15., 90.1, 5.)
PAIR_WEIGHT = .35
PAZY_WEIGHT = .10


# ------------------------------------------------------------------ shared helpers

def _mask_frame(clf, X):
    p = np.zeros((len(X), len(CM.MASKS)))
    raw = clf.predict_proba(X)
    for j, label in enumerate(clf.classes_):
        p[:, int(np.flatnonzero(CM.MASKS == int(label))[0])] = raw[:, j]
    return p / np.maximum(p.sum(axis=1, keepdims=True), 1e-20)


def _kde_over_targets(pred, y, w, bandwidth):
    outcomes = CM.outcome(y)
    counts = Counter(outcomes)
    kernel = np.exp(-.5 * ((pred[:, None] - y[None, :]) / bandwidth) ** 2)
    kernel *= w / np.sqrt([counts[m] for m in outcomes])
    p = np.zeros((len(pred), len(CM.MASKS)))
    for i, m in enumerate(CM.MASKS):
        p[:, i] = kernel[:, outcomes == m].sum(axis=1)
    return p / np.maximum(p.sum(axis=1, keepdims=True), 1e-20)


def _esm_matrix(feats):
    cols = [k for k in feats[0] if k.startswith("esm_")]
    return np.array([[f.get(k) if f.get(k) is not None else np.nan for k in cols]
                     for f in feats], float)


def _grid_scores_to_mask_dist(s):
    """Per-grid-point cover scores -> outcome-mask distribution (geometric pairing)."""
    v = np.zeros((len(s), len(CM.MASKS)))
    for i, m in enumerate(CM.MASKS):
        if m == 0:
            continue
        bits = np.flatnonzero(CM.COVER[i] > 0)
        v[:, i] = s[:, bits[0]] if len(bits) == 1 else np.sqrt(s[:, bits[0]] * s[:, bits[1]])
    return v / np.maximum(v.sum(axis=1, keepdims=True), 1e-20)


# ---------------------------------------------------- 1. score-aware tree ensembles

def _tree_fit(ctx, rows, feats, X, y, g, w, params=None):
    import lightgbm as lgb
    clf = lgb.LGBMClassifier(**{**LGB_BASE, **(params or {})})
    clf.fit(X, CM.outcome(y), sample_weight=w)
    return clf


def _tree_dist(model, rows, feats, X):
    return _mask_frame(model, X)


def _reg_make(objective, bandwidth):
    def fit(ctx, rows, feats, X, y, g, w):
        import lightgbm as lgb
        clf = lgb.LGBMRegressor(objective=objective, **LGB_BASE)
        clf.fit(X, y, sample_weight=w)
        return {"clf": clf, "y": y, "w": w}

    def dist(model, rows, feats, X):
        return _kde_over_targets(model["clf"].predict(X), model["y"], model["w"], bandwidth)
    return {"make_ctx": _plain_ctx, "fit": fit, "dist": dist}


def _sk_make(kind):
    def fit(ctx, rows, feats, X, y, g, w):
        from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
        cls = RandomForestClassifier if kind == "forest" else ExtraTreesClassifier
        clf = cls(n_estimators=300, min_samples_leaf=5 if kind == "extra5" else 2,
                  max_features=.8, n_jobs=1, random_state=SEED)
        clf.fit(X, CM.outcome(y), sample_weight=w)
        return clf
    return {"make_ctx": _plain_ctx, "fit": fit, "dist": _tree_dist}


# ------------------------------------------------------- 2. temperature-ranking models

def _augment_thresholds(X, y, w, thresholds=THRESHOLDS):
    n = len(X)
    Xa = np.repeat(X, len(thresholds), axis=0)
    tcols = np.tile(thresholds, n)
    Xa = np.column_stack([Xa, tcols])
    ya = (np.repeat(y, len(thresholds)) > tcols).astype(int)
    wa = np.repeat(w / len(thresholds), len(thresholds))
    return Xa, ya, wa


def _ordinal_fit(ctx, rows, feats, X, y, g, w, pair_weight=PAIR_WEIGHT, num_leaves=12):
    import lightgbm as lgb
    pairs = ctx["pairs"]
    Xa, ya, wa = _augment_thresholds(X, y, w)
    if pairs and pair_weight > 0:
        pf = C.dense_frame(C.featurise(pairs)).reindex(columns=ctx["columns"])
        mids = np.array([(float(p["temperature_1"]) + float(p["temperature_2"])) / 2
                         for p in pairs])
        Xp = np.column_stack([ctx["enc"].transform(pf), mids])
        cnt = Counter(p.get("experiment_id") for p in pairs)
        wy = np.array([pair_weight / max(cnt[p.get("experiment_id")], 1) for p in pairs])
        winners = np.array([float(p["temperature_1"]) if p["preferred"] == 1
                            else float(p["temperature_2"]) for p in pairs])
        ya2 = (winners > mids).astype(int)
        Xa = np.vstack([Xa, Xp])
        ya = np.concatenate([ya, ya2])
        wa = np.concatenate([wa, wy])
    clf = lgb.LGBMClassifier(**{**LGB_BASE, "num_leaves": num_leaves})
    clf.fit(Xa, ya, sample_weight=wa)
    return {"clf": clf}


def _ordinal_dist(model, rows, feats, X):
    n = len(rows)
    Xr = np.repeat(X, len(THRESHOLDS), axis=0)
    Xa = np.column_stack([Xr, np.tile(THRESHOLDS, n)])
    proba = model["clf"].predict_proba(Xa)
    p1 = proba[:, list(model["clf"].classes_).index(1)]
    survival = np.minimum.accumulate(p1.reshape(n, len(THRESHOLDS)), axis=1)
    masses = -np.diff(np.column_stack([np.ones(len(rows)), survival,
                                       np.zeros(len(rows))]), axis=1)
    p = np.zeros((len(rows), len(CM.MASKS)))
    for i, m in enumerate(CM.MASKS):
        p[:, i] = masses[:, CM.outcome(CENTERS) == m].sum(axis=1)
    return p / np.maximum(p.sum(axis=1, keepdims=True), 1e-20)


def _cover_fit(ctx, rows, feats, X, y, g, w, params=None):
    """Candidate-cover model: one row per (record, grid candidate)."""
    import lightgbm as lgb
    n, k = len(X), len(CM.GRID)
    Xr = np.repeat(X, k, axis=0)
    cand = np.tile(CM.GRID, n)
    Xr = np.column_stack([Xr, cand])
    lab = (np.abs(cand - np.repeat(y, k)) <= 5.).astype(int)
    clf = lgb.LGBMClassifier(**{**LGB_BASE, **(params or {})})
    clf.fit(Xr, lab, sample_weight=np.repeat(w, k))
    return {"clf": clf}


def _cover_dist(model, rows, feats, X):
    n, k = len(X), len(CM.GRID)
    Xr = np.repeat(X, k, axis=0)
    cand = np.tile(CM.GRID, n)
    Xr = np.column_stack([Xr, cand])
    s = model["clf"].predict_proba(Xr)[:, 1].reshape(n, k)
    return _grid_scores_to_mask_dist(s)


def _bt_fit(ctx, rows, feats, X, y, g, w):
    """Pure pairwise tournament: P(prefer a over b) from comparisons only."""
    import lightgbm as lgb
    pairs = ctx["pairs"]
    if len(pairs) < 50:
        return None
    pf = C.dense_frame(C.featurise(pairs))
    Z = ctx["enc"].transform(pf)
    win = np.array([float(p["temperature_1"]) if p["preferred"] == 1
                    else float(p["temperature_2"]) for p in pairs])
    lose = np.array([float(p["temperature_2"]) if p["preferred"] == 1
                     else float(p["temperature_1"]) for p in pairs])
    from collections import Counter
    cnt = Counter(p.get("experiment_id") for p in pairs)
    pw = np.array([1.0 / max(cnt[p.get("experiment_id")], 1) for p in pairs])
    Z = np.column_stack([Z, win, lose, win - lose])
    clf = lgb.LGBMClassifier(**{**LGB_BASE, "num_leaves": 15})
    clf.fit(Z, (win > lose).astype(int), sample_weight=pw)
    return {"clf": clf, "enc": ctx["enc"]}


def _bt_dist(model, rows, feats, X):
    if model is None:
        return np.full((len(rows), len(CM.MASKS)), 1.0 / (len(CM.MASKS) - 1))
    pf = C.dense_frame(feats)
    Z0 = model["enc"].transform(pf)
    s = np.zeros((len(rows), len(CM.GRID)))
    for i in range(len(CM.GRID)):
        for j in range(len(CM.GRID)):
            if i == j:
                continue
            num = np.tile([CM.GRID[i], CM.GRID[j], CM.GRID[i] - CM.GRID[j]], (len(rows), 1))
            s[:, i] += model["clf"].predict_proba(np.column_stack([Z0, num]))[:, 1]
    q = s / s.sum(axis=1, keepdims=True).clip(1e-20)
    return _grid_scores_to_mask_dist(q)


# ------------------------------------------------- 3. sequence-similarity / kNN models

def _knn_fit(ctx, rows, feats, X, y, g, w, k=15):
    E = np.nan_to_num(_esm_matrix(feats), nan=0.0)
    E = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9)
    return {"E": E, "y": y, "w": w, "k": k, "poly": [r.get("polymer") for r in rows]}


def _knn_dist(model, rows, feats, X, bandwidth=10., sigma=.15):
    E = np.nan_to_num(_esm_matrix(feats), nan=0.0)
    E = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9)
    sims = E @ model["E"].T
    k = min(model["k"], model["E"].shape[0])
    idx = np.argsort(-sims, axis=1)[:, :k]
    d = 1.0 - np.take_along_axis(sims, idx, axis=1)
    ker = np.exp(-.5 * (d / sigma) ** 2) * model["w"][idx]
    same = (np.array(model["poly"])[idx] == np.array([r.get("polymer") for r in rows])[:, None])
    ker = ker * np.where(same, 2.0, 1.0)
    p = np.zeros((len(rows), len(CM.MASKS)))
    for a in range(len(rows)):
        for j, mj in enumerate(CM.outcome(model["y"][idx[a]])):
            p[a, int(np.flatnonzero(CM.MASKS == mj)[0])] += ker[a, j]
    return p / np.maximum(p.sum(axis=1, keepdims=True), 1e-20)


def _knn_tree_fit(ctx, rows, feats, X, y, g, w, k=15, alpha=8.0):
    """Tree classifier + kNN-in-ESM-space and target-encoding features."""
    import lightgbm as lgb
    E = np.nan_to_num(_esm_matrix(feats), nan=0.0)
    E = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9)
    poly = [r.get("polymer") for r in rows]
    sims = E @ E.T
    np.fill_diagonal(sims, -1.0)
    idx = np.argsort(-sims, axis=1)[:, :k]
    d = 1.0 - np.take_along_axis(sims, idx, axis=1)
    ker = np.exp(-.5 * (d / .15) ** 2) * w[idx]
    same = (np.array(poly)[idx] == np.array(poly)[:, None])
    ker = ker * np.where(same, 2.0, 1.0)
    knn_mean = (ker * y[idx]).sum(1) / np.maximum(ker.sum(1), 1e-9)
    knn_near = (ker * (np.abs(y[idx] - knn_mean[:, None]) <= 5.)).sum(1) \
        / np.maximum(ker.sum(1), 1e-9)
    gm = float(np.mean(y))

    def enc(keys):
        s, n = defaultdict(float), Counter()
        for key, yi in zip(keys, y):
            s[key] += yi
            n[key] += 1
        mean = np.array([(s[kk] + alpha * gm) / (n[kk] + alpha) for kk in keys])
        cnt = np.array([n[kk] for kk in keys], float)
        return mean, cnt, {kk: ((s[kk] + alpha * gm) / (n[kk] + alpha), n[kk]) for kk in s}

    pm, pn, pmap = enc(poly)
    om, on, omap = enc([r.get("identity_organism") for r in rows])
    extra = np.column_stack([knn_mean, knn_near, pm, pn, om, on])
    clf = lgb.LGBMClassifier(**LGB_BASE)
    clf.fit(np.column_stack([X, extra]), CM.outcome(y), sample_weight=w)
    return {"clf": clf, "E": E, "y": y, "w": w, "k": k, "poly": poly,
            "pmap": pmap, "omap": omap, "gm": gm, "alpha": alpha}


def _knn_tree_dist(model, rows, feats, X):
    E = np.nan_to_num(_esm_matrix(feats), nan=0.0)
    E = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9)
    sims = E @ model["E"].T
    k = min(model["k"], model["E"].shape[0])
    idx = np.argsort(-sims, axis=1)[:, :k]
    d = 1.0 - np.take_along_axis(sims, idx, axis=1)
    ker = np.exp(-.5 * (d / .15) ** 2) * model["w"][idx]
    same = (np.array(model["poly"])[idx] == np.array([r.get("polymer") for r in rows])[:, None])
    ker = ker * np.where(same, 2.0, 1.0)
    knn_mean = (ker * model["y"][idx]).sum(1) / np.maximum(ker.sum(1), 1e-9)
    knn_near = (ker * (np.abs(model["y"][idx] - knn_mean[:, None]) <= 5.)).sum(1) \
        / np.maximum(ker.sum(1), 1e-9)

    def lookup(keys, m):
        a = model["alpha"]
        return np.array([m.get(kk, (model["gm"], 0.0))[0] for kk in keys]), \
            np.array([m.get(kk, (0.0, 0.0))[1] for kk in keys], float)
    pm, pn = lookup([r.get("polymer") for r in rows], model["pmap"])
    om, on = lookup([r.get("identity_organism") for r in rows], model["omap"])
    extra = np.column_stack([knn_mean, knn_near, pm, pn, om, on])
    return _mask_frame(model["clf"], np.column_stack([X, extra]))


# ------------------------------------------------------------- 4. PAZy-augmented kinds

def _plain_ctx(rows, pairs):
    return {"pairs": pairs, "assays": [],
            "columns": list(C.dense_frame(C.featurise(rows)).columns)}


def _pazy_ctx(rows, pairs):
    """PAZy assays restricted to papers of the current training fold."""
    allowed = {C.norm_doi(r.get("doi")) for r in rows} | \
        {C.norm_doi(r.get("doi")) for r in pairs}
    allowed.discard("")
    assays = [a for a in C.load_pazy() if a["doi"] in allowed]
    return {"pairs": pairs, "assays": assays,
            "columns": list(C.dense_frame(C.featurise(rows)).columns)}


def _pazy_prior_fit(ctx, rows, feats, X, y, g, w):
    a = ctx["assays"]
    return {"T": np.array([x["T"] for x in a], float) if a else np.zeros(0),
            "act": np.array([x["activity"] if x["activity"] else 1.0 for x in a], float)
            if a else np.zeros(0),
            "fam": [x["family"] for x in a] if a else []}


def _pazy_family(polymer):
    """PAZy family key for a benchmark polymer value ('Nylon 6' -> 'NYLON' etc.)."""
    parts = str(polymer or "").split()
    return parts[0].upper() if parts else ""


def _pazy_prior_dist(model, rows, feats, X, bandwidth=10.):
    if len(model["T"]) == 0:
        return np.full((len(rows), len(CM.MASKS)), 1.0 / (len(CM.MASKS) - 1))
    W = model["act"] / max(model["act"].mean(), 1e-9)
    p = np.zeros((len(rows), len(CM.MASKS)))
    for i, r in enumerate(rows):
        fam = _pazy_family(r.get("polymer"))
        sel = np.array([bool(fam) and (f == fam or fam.startswith(f) or f.startswith(fam))
                        for f in model["fam"]])
        T = model["T"][sel] if sel.any() else model["T"]
        ww = W[sel] if sel.any() else W
        q = (np.exp(-.5 * ((T[None, :] - CM.GRID[:, None]) / bandwidth) ** 2) * ww[None, :]) \
            .sum(axis=1)
        p[i] = _grid_scores_to_mask_dist((q / q.sum().clip(1e-20))[None, :])[0]
    return p


def _pazy_feat_fit(ctx, rows, feats, X, y, g, w):
    """Tree classifier + PAZy curve features (activity-weighted temperature stats)."""
    import lightgbm as lgb
    zf = _pazy_curve_features(ctx["assays"], rows)
    clf = lgb.LGBMClassifier(**LGB_BASE)
    clf.fit(np.column_stack([X, zf]), CM.outcome(y), sample_weight=w)
    return {"clf": clf, "assays": ctx["assays"]}


def _pazy_curve_features(assays, rows):
    """Per-row PAZy curve features: activity-weighted temperature stats per family."""
    by_fam = defaultdict(list)
    for a in assays:
        if a["family"]:
            by_fam[a["family"]].append(a)
    out = np.zeros((len(rows), 3))
    for i, r in enumerate(rows):
        fam = _pazy_family(r.get("polymer"))
        sel = [a for f, aa in by_fam.items()
               for a in aa if bool(fam) and (f == fam or fam.startswith(f) or f.startswith(fam))]
        if not sel:
            sel = list(assays)
        if not sel:
            continue
        T = np.array([a["T"] for a in sel], float)
        A = np.array([a["activity"] if a["activity"] else 1.0 for a in sel], float)
        A = A / max(A.mean(), 1e-9)
        out[i] = [np.average(T, weights=A), np.percentile(T, 75), len(sel)]
    return out


def _pazy_feat_dist(model, rows, feats, X):
    zf = _pazy_curve_features(model["assays"], rows)
    return _mask_frame(model["clf"], np.column_stack([X, zf]))


def _pairs_pseudo_records(pairs, min_votes=2):
    """Win-count pseudo-optima from training comparisons (weak labels, low weight)."""
    from collections import defaultdict
    votes = defaultdict(lambda: defaultdict(float))
    exp_counts = Counter(p.get("experiment_id") for p in pairs)
    for p in pairs:
        t1, t2 = float(p["temperature_1"]), float(p["temperature_2"])
        if t1 == t2:
            continue
        win = t1 if p["preferred"] == 1 else t2
        cnt = max(exp_counts[p.get("experiment_id")], 1)
        votes[p.get("experiment_id")][win] += 1.0 / cnt
    out = []
    for exp, tv in votes.items():
        if sum(tv.values()) < min_votes:
            continue
        t_star = max(tv, key=tv.get)
        conf = tv[t_star] / sum(tv.values())
        template = next(p for p in pairs if p.get("experiment_id") == exp)
        rec = dict(template)
        rec["best_temperature"] = float(t_star)
        out.append((rec, conf))
    return out


def _pairs_aug_fit(ctx, rows, feats, X, y, g, w, pseudo_weight=0.3, params=None,
                   use_identity=True):
    """Mask classifier on labels + win-count pseudo-labels from training comparisons."""
    import lightgbm as lgb
    pairs = ctx["pairs"]
    Xs, ys, ws = [X], [y], [w]
    if pairs:
        pseudo = _pairs_pseudo_records(pairs)
        if pseudo:
            prows = [r for r, _ in pseudo]
            pconf = np.array([c for _, c in pseudo])
            pf = C.dense_frame(C.featurise(prows)).reindex(columns=ctx["columns"])
            Xp = ctx["enc"].transform(pf)
            Xs.append(Xp)
            ys.append(np.array([r["best_temperature"] for r in prows], float))
            ws.append(pseudo_weight * pconf)
    clf = lgb.LGBMClassifier(**{**LGB_BASE, **(params or {})})
    clf.fit(np.vstack(Xs), CM.outcome(np.concatenate(ys)),
            sample_weight=np.concatenate(ws))
    return clf


def _pairs_aug_kind(pseudo_weight=0.3, num_leaves=12):
    return {"make_ctx": _plain_ctx,
            "fit": lambda *a, **k: _pairs_aug_fit(*a, pseudo_weight=pseudo_weight,
                                                  params={"num_leaves": num_leaves}, **k),
            "dist": _tree_dist}


# --------------------------------------------- 6. knowledge-informed kinds (round 2)
#
# These features encode *external biological prior knowledge*, not benchmark labels:
# which genera/phyla are (hyper)thermophilic or psychrophilic, thermophile species
# epithets, and sequence compositional thermostability proxies (aliphatic index,
# proline/glycine/cysteine/aromatic content). All are computable from the prediction
# sample (organism, genus/phylum features, enzyme_sequence) before any experiment.

THERMO_GENUS = {
    "Thermus", "Meiothermus", "Thermotoga", "Thermococcus", "Pyrococcus",
    "Sulfolobus", "Methanocaldococcus", "Methanothermobacter", "Geobacillus",
    "Anoxybacillus", "Aquifex", "Rhodothermus", "Thermosynechococcus",
    "Thermobifida", "Thermomonospora", "Mycothermus", "Myceliophthora",
    "Caldimonas", "Alicyclobacillus", "Caldibacillus", "Thermoanaerobacter",
    "Caldicellulosiruptor", "Fervidobacterium", "Thermocrinis", "Hydrogenobacter",
    "Chloroflexus", "Roseiflexus", "Thermomicrobium", "Thermoleophilum",
    "Laceyella", "Saccharomonospora", "Thermopolyspora", "Rasamsonia", "Thielavia",
}
HYPERTHERMO_GENUS = {"Sulfolobus", "Pyrococcus", "Methanocaldococcus", "Aquifex"}
PSYCHRO_GENUS = {"Psychrobacter", "Psychromonas", "Pseudoalteromonas", "Colwellia",
                 "Moritella", "Psychroflexus", "Glaciecola", "Polaribacter",
                 "Geomyces", "Moesziomyces"}
THERMO_PHYLUM = {"Thermotogota", "Chloroflexota", "Methanobacteriota",
                 "Crenarchaeota", "Thermodesulfobiota"}

THERMO_EPITHET = ("thermophil", "thermoleophil", "thermoamylovor", "thermotolerans",
                  "thermocatenulatus", "stearothermophilus", "thermoautotrophicum",
                  "thermocellum", "thermosaccharolyticum")
COLD_EPITHET = ("psychro", "antarctic", "arctic", "cryophil")


def _thermal_class(row):
    f = row.get("features") or {}

    def _s(v):
        return v.strip() if isinstance(v, str) else ""

    genus = _s(f.get("genus"))
    phylum = _s(f.get("phylum"))
    org = _s(row.get("organism")).lower()
    if genus in HYPERTHERMO_GENUS:
        c = 2.0
    elif genus in THERMO_GENUS:
        c = 1.0
    elif genus in PSYCHRO_GENUS:
        c = -1.0
    elif phylum in THERMO_PHYLUM:
        c = 1.0
    else:
        c = 0.0
    if c == 0.0 and any(e in org for e in THERMO_EPITHET):
        c = 1.0
    cold = c < 0 or any(e in org for e in COLD_EPITHET)
    return [c, float(c != 0.0), float(cold)]


def _seq_extra(row):
    seq = row.get("enzyme_sequence") or ""
    n = max(len(seq), 1)
    c = Counter(seq)
    return [100.0 * (c["A"] / n + 2.9 * c["V"] / n + 3.9 * (c["I"] + c["L"]) / n),  # aliphatic idx
            c["P"] / n, c["G"] / n, c["C"] / n,
            (c["F"] + c["W"] + c["Y"]) / n,
            (c["I"] + c["V"]) / n, (c["E"] + c["K"]) / n, (c["N"] + c["Q"]) / n]


def _know_matrix(rows):
    return np.array([_thermal_class(r) + _seq_extra(r) for r in rows], float)


def _aug_frame(frame):
    """Append knowledge-driven columns to a dense feature frame.

    Uses only frame content (genus/phylum/organism strings, aa_ composition), so the
    same augmentation applies to training rows, pair rows and predict samples."""
    import pandas as pd
    cols = list(frame.columns)
    genus = frame["genus"] if "genus" in cols else pd.Series([None] * len(frame))
    phylum = frame["phylum"] if "phylum" in cols else pd.Series([None] * len(frame))
    org = frame["identity_organism"] if "identity_organism" in cols \
        else pd.Series([None] * len(frame))
    rows_like = [{"features": {"genus": g, "phylum": p}, "organism": o}
                 for g, p, o in zip(genus, phylum, org)]
    th = np.array([_thermal_class(r) for r in rows_like], float)
    aa = {k: (frame[k].to_numpy(float) if k in cols else np.zeros(len(frame)))
          for k in [f"aa_{a}" for a in "ACDEFGHIKLMNPQRSTVWY"]}
    seq_cols = pd.DataFrame({
        "know_aliphatic": 100 * (aa["aa_A"] + 2.9 * aa["aa_V"] + 3.9 * (aa["aa_I"] + aa["aa_L"])),
        "know_proline": aa["aa_P"], "know_glycine": aa["aa_G"], "know_cys": aa["aa_C"],
        "know_aromatic": aa["aa_F"] + aa["aa_W"] + aa["aa_Y"],
        "know_iv": aa["aa_I"] + aa["aa_V"], "know_ek": aa["aa_E"] + aa["aa_K"],
        "know_nq": aa["aa_N"] + aa["aa_Q"],
    })
    out = pd.concat([frame.reset_index(drop=True),
                     pd.DataFrame(th, columns=["know_thermal", "know_thermal_flag",
                                               "know_cold"]),
                     seq_cols.reset_index(drop=True)], axis=1)
    return out


def _weights_tail(y, beta=.7):
    """Stronger tail up-weighting than the official training weights."""
    gr = np.digitize(y, [30., 50., 70.], right=True)
    n = np.bincount(gr, minlength=4)
    return .3 + beta * len(y) / (4 * np.maximum(1, n[gr]))


def _know_kind(kind_name, tail_beta=0.0):
    """Run a base kind on the knowledge-augmented design matrix (own encoder)."""
    base = KINDS[kind_name]

    def fit(ctx, rows, feats, X, y, g, w):
        aug = _aug_frame(C.dense_frame(feats))
        enc2 = C.Encoder(aug).fit(aug)
        w2 = _weights_tail(y, tail_beta) if tail_beta else w
        sub = dict(ctx, enc=enc2, columns=list(aug.columns))
        model = base["fit"](sub, rows, feats, enc2.transform(aug), y, g, w2)
        model["enc2"] = enc2
        return model

    def dist(model, rows, feats, X):
        aug = _aug_frame(C.dense_frame(feats))
        return base["dist"](model, rows, feats, model["enc2"].transform(aug))
    return {"make_ctx": base["make_ctx"], "fit": fit, "dist": dist}


def _sharp(alpha):
    def post(p):
        q = np.clip(p, 1e-12, None) ** alpha
        return q / q.sum(axis=1, keepdims=True)
    return post


def _posted(kind, alpha):
    base = dict(KINDS[kind])
    base["post"] = _sharp(alpha)
    return base


# ---------------------------------------------------------------------- registry

KINDS = {
    "boost7": {"make_ctx": _plain_ctx,
               "fit": lambda *a, **k: _tree_fit(*a, params={"num_leaves": 7}, **k),
               "dist": _tree_dist},
    "boost15": {"make_ctx": _plain_ctx,
                "fit": lambda *a, **k: _tree_fit(*a, params={"num_leaves": 15}, **k),
                "dist": _tree_dist},
    "boost24": {"make_ctx": _plain_ctx,
                "fit": lambda *a, **k: _tree_fit(*a, params={"num_leaves": 24}, **k),
                "dist": _tree_dist},
    "extra2": _sk_make("extra2"),
    "extra5": _sk_make("extra5"),
    "forest": _sk_make("forest"),
    "reg_mae": _reg_make("l1", 8.0),
    "reg_rmse": _reg_make("l2", 8.0),
    "reg_mae_bw4": _reg_make("l1", 4.0),
    "reg_mae_bw12": _reg_make("l1", 12.0),
    "reg_rmse_bw12": _reg_make("l2", 12.0),
    "ordinal": {"make_ctx": _plain_ctx, "fit": _ordinal_fit, "dist": _ordinal_dist},
    "ordinal_deep": {"make_ctx": _plain_ctx,
                     "fit": lambda *a, **k: _ordinal_fit(*a, num_leaves=24, **k),
                     "dist": _ordinal_dist},
    "ordinal_nopair": {"make_ctx": _plain_ctx,
                       "fit": lambda *a, **k: _ordinal_fit(*a, pair_weight=0.0, **k),
                       "dist": _ordinal_dist},
    "cover": {"make_ctx": _plain_ctx, "fit": _cover_fit, "dist": _cover_dist},
    "knn_dist": {"make_ctx": _plain_ctx, "fit": _knn_fit, "dist": _knn_dist},
    "knn_boost": {"make_ctx": _plain_ctx, "fit": _knn_tree_fit, "dist": _knn_tree_dist},
    "bt_curve": {"make_ctx": _plain_ctx, "fit": _bt_fit, "dist": _bt_dist},
    "pazy_prior": {"make_ctx": _pazy_ctx, "fit": _pazy_prior_fit, "dist": _pazy_prior_dist},
    "pazy_feat": {"make_ctx": _pazy_ctx, "fit": _pazy_feat_fit, "dist": _pazy_feat_dist},
    "pairs_aug": _pairs_aug_kind(0.3),
    "pairs_aug_light": _pairs_aug_kind(0.1),
}

KINDS.update({
    "know_boost": _know_kind("boost15"),
    "know_ord": _know_kind("ordinal"),
    "know_reg": _know_kind("reg_mae"),
    "know_ord_tail": _know_kind("ordinal", tail_beta=.7),
    "ordinal_sh15": _posted("ordinal", 1.5),
    "ordinal_sh20": _posted("ordinal", 2.0),
    "reg_sh15": _posted("reg_mae", 1.5),
})

# ------------------------------------------------------- 7. round-2 diversity kinds

def _quant_fit(ctx, rows, feats, X, y, g, w):
    """Distributional regression: quantile objectives trace an estimated CDF."""
    import lightgbm as lgb
    qs = [.05, .15, .3, .45, .6, .75, .9]
    models = []
    for q in qs:
        m = lgb.LGBMRegressor(objective="quantile", alpha=q, **LGB_BASE)
        m.fit(X, y, sample_weight=w)
        models.append(m)
    return {"models": models, "qs": qs}


def _quant_dist(model, rows, feats, X):
    qs = np.array(model["qs"])
    preds = np.column_stack([m.predict(X) for m in model["models"]])
    preds = np.sort(preds, axis=1)                       # enforce monotone CDF
    # P(|y - g| <= 5) per grid point, from the estimated CDF
    hit = np.zeros((len(preds), len(CM.GRID)))
    for i in range(len(preds)):
        knots = np.concatenate([[preds[i, 0] - 30.], preds[i]])
        cdf_hi = np.interp(CM.GRID + 5., knots, np.concatenate([[0.], qs]))
        cdf_lo = np.interp(CM.GRID - 5., knots, np.concatenate([[0.], qs]))
        hit[i] = np.clip(cdf_hi - cdf_lo, 0., 1.)
    return _grid_scores_to_mask_dist(hit)


def _family_prior_fit(ctx, rows, feats, X, y, g, w):
    """Polymer-family win-temperature prior from training comparisons only."""
    from collections import defaultdict
    wins_by_poly = defaultdict(list)
    exp_counts = Counter(p.get("experiment_id") for p in ctx["pairs"])
    for p in ctx["pairs"]:
        t1, t2 = float(p["temperature_1"]), float(p["temperature_2"])
        if t1 == t2:
            continue
        win = t1 if p["preferred"] == 1 else t2
        wins_by_poly[p.get("polymer")].append((win, 1.0 / max(exp_counts[p.get("experiment_id")], 1)))
    global_wins = [x for ws in wins_by_poly.values() for x in ws]
    return {"by_poly": dict(wins_by_poly), "global": global_wins}


def _family_prior_dist(model, rows, feats, X, bandwidth=10.):
    prior = np.zeros((len(rows), len(CM.GRID)))
    for i, r in enumerate(rows):
        wins = model["by_poly"].get(r.get("polymer"), model["global"])
        if not wins:
            continue
        T = np.array([t for t, _ in wins])
        W = np.array([ww for _, ww in wins])
        ker = np.exp(-.5 * ((T[None, :] - CM.GRID[:, None]) / bandwidth) ** 2) * W[None, :]
        q = ker.sum(axis=1)
        prior[i] = q / q.sum().clip(1e-20)
    return prior


def _famprior_kind(kind_name, beta=.15):
    base = KINDS[kind_name]

    def dist(model, rows, feats, X):
        p = base["dist"](model, rows, feats, X)
        prior = _family_prior_dist(model["famprior_wins"], rows, feats, X)
        prior = _grid_scores_to_mask_dist(prior)
        mix = (1. - beta) * p + beta * prior
        return mix / np.maximum(mix.sum(axis=1, keepdims=True), 1e-20)

    def fit(ctx, rows, feats, X, y, g, w):
        model = base["fit"](ctx, rows, feats, X, y, g, w)
        model["famprior_wins"] = _family_prior_fit(ctx, rows, feats, X, y, g, w)
        return model
    return {"make_ctx": base["make_ctx"], "fit": fit, "dist": dist}


def _bag_kind(reg, leaves=12, n=3, bandwidth=8.0):
    """Seed-bag a boosted model (feature-subsampling randomness gives diversity)."""
    def fit(ctx, rows, feats, X, y, g, w):
        import lightgbm as lgb
        models = []
        for s in range(n):
            if reg:
                m = lgb.LGBMRegressor(objective="l1",
                                      **{**LGB_BASE, "random_state": SEED + 7919 * s})
                m.fit(X, y, sample_weight=w)
            else:
                m = lgb.LGBMClassifier(
                    **{**LGB_BASE, "num_leaves": leaves,
                       "random_state": SEED + 7919 * s})
                m.fit(X, CM.outcome(y), sample_weight=w)
            models.append(m)
        return {"models": models, "y": y, "w": w}

    def dist(model, rows, feats, X):
        if reg:
            ps = [_kde_over_targets(m.predict(X), model["y"], model["w"], bandwidth)
                  for m in model["models"]]
        else:
            ps = [_mask_frame(m, X) for m in model["models"]]
        p = np.mean(ps, axis=0)
        return p / np.maximum(p.sum(axis=1, keepdims=True), 1e-20)
    return {"make_ctx": _plain_ctx, "fit": fit, "dist": dist}


KINDS.update({
    "quant": {"make_ctx": _plain_ctx, "fit": _quant_fit, "dist": _quant_dist},
    "famprior_ord": _famprior_kind("ordinal", beta=.15),
    "famprior_reg": _famprior_kind("reg_mae", beta=.15),
    "ord_bag": _bag_kind(reg=False, leaves=12),
    "reg_bag": _bag_kind(reg=True),
    "boost_dart": {"make_ctx": _plain_ctx,
                   "fit": lambda *a, **k: _tree_fit(*a, params={
                       "boosting_type": "dart", "drop_rate": .1,
                       "n_estimators": 200, "num_leaves": 15}, **k),
                   "dist": _tree_dist},
    "boost_frac5": {"make_ctx": _plain_ctx,
                    "fit": lambda *a, **k: _tree_fit(*a, params={
                        "colsample_bytree": .5, "num_leaves": 15}, **k),
                    "dist": _tree_dist},
})
