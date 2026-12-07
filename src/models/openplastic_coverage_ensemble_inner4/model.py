"""Coverage ensemble for dataset v1.0.1 (OpenPlastic-CoverageEnsemble-v1.0.1).

Built on the previous coverage-ensemble generation (official 60.29 on this dataset):

- Adds a tail-weighted, knowledge-featured ordinal kind (thermophile/psychrophile
  class from genus/phylum/organism epithets -- external biological prior knowledge,
  no benchmark labels -- plus aliphatic index and compositional thermostability
  proxies) and a quantile-regression distribution kind to the candidate pool.
- Policy optimization inside train(), on paper-disjoint inner out-of-fold
  predictions (4-fold GroupKFold: each inner kind is trained on 75% of training
  papers, closer to the deployed full fit, and selection pools 4 OOF blocks instead
  of 3) followed by greedy forward ensemble and coordinate ascent on continuous
  mixture weights under the official utility. Per-group overrides and distribution
  sharpening were evaluated and rejected (they need the true group or add noise;
  src/research/experiments/mixture_sim.py).

Inner validation, recommendation policy, scoring semantics and the label-blind
feature set are unchanged from the previous generation (asserted by tests). Pairwise
comparisons, PAZy assays, kNN-ESM similarity and family-prior blends were
re-evaluated under paper-grouped inner validation and contribute no gain
(src/research/experiments/). No file or network IO. Seed 1729.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import numpy as np

GRID = np.arange(20., 91., 10.)
MASKS = np.array([0] + [1 << i for i in range(8)] + [3 << i for i in range(7)])
COVER = ((MASKS[:, None] & (1 << np.arange(8))) != 0).astype(float)
SEED = 1729
THRESHOLDS = np.arange(17.5, 90., 5.)
CENTERS = np.arange(15., 90.1, 5.)
PAIR_WEIGHT = .35
PSEUDO_WEIGHT = .25
TAIL_BETA = .7
LGB_BASE = dict(n_estimators=350, num_leaves=12, learning_rate=.035, reg_lambda=5.,
                min_child_samples=10, colsample_bytree=.85, random_state=SEED,
                n_jobs=2, verbosity=-1)

_FEATURE_CACHE: dict[str, dict] = {}


def outcome(y):
    return np.array([int(sum((1 << i) for i, t in enumerate(GRID) if abs(t-v) <= 5.)) for v in y])


def weights(y):
    g = np.digitize(y, [30., 50., 70.], right=True)
    n = np.bincount(g, minlength=4)
    return .6 + .4 * len(y) / (4 * np.maximum(1, n[g]))


def weights_tail(y, beta=TAIL_BETA):
    """Stronger tail up-weighting for the knowledge-ordinal kind."""
    g = np.digitize(y, [30., 50., 70.], right=True)
    n = np.bincount(g, minlength=4)
    return .3 + beta * len(y) / (4 * np.maximum(1, n[g]))


def features(row):
    out = dict(row.get('features', {}))
    for key in ['polymer', 'organism', 'enzyme_id']:
        out['identity_' + key] = row.get(key)
    seq = row.get('enzyme_sequence') or ''
    if seq:
        for aa in 'ACDEFGHIKLMNPQRSTVWY':
            out['aa_' + aa] = seq.count(aa) / len(seq)
        out['sequence_length'] = len(seq)
        out['aa_charge'] = sum(seq.count(a) for a in 'KR') / len(seq) - sum(seq.count(a) for a in 'DE') / len(seq)
    return out


def featurise(rows):
    out = []
    for r in rows:
        key = r.get('id') or repr(sorted(r.items()))
        f = _FEATURE_CACHE.get(key)
        if f is None:
            f = features(r)
            _FEATURE_CACHE[key] = f
        out.append(f)
    return out


def dense_frame(feats):
    import pandas as pd
    names = sorted({k for f in feats for k in f})
    cats = [k for k in names if any(isinstance(f.get(k), str) for f in feats)]
    data = {}
    for k in names:
        if k in cats:
            data[k] = [str(f[k]) if f.get(k) is not None else '__missing__' for f in feats]
        else:
            data[k] = [float(f[k]) if isinstance(f.get(k), (float, int)) else np.nan
                       for f in feats]
    return pd.DataFrame(data, columns=names)


class Encoder:
    """One-hot categories, median-imputed numerics with missing indicators."""

    def __init__(self, frame):
        from sklearn.compose import ColumnTransformer
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import OneHotEncoder
        self.columns = list(frame.columns)
        self.cats = [c for c in self.columns if frame[c].dtype == object]
        self.ct = ColumnTransformer(
            [('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), self.cats),
             ('num', make_pipeline(SimpleImputer(strategy='median', add_indicator=True,
                                                  keep_empty_features=True)),
              [c for c in self.columns if c not in self.cats])],
            verbose_feature_names_out=False)

    def _prepare(self, frame):
        import pandas as pd
        frame = frame.reindex(columns=self.columns)
        fixed = {}
        for c in self.columns:
            col = frame[c]
            if c in self.cats:
                fixed[c] = [('__missing__' if v is None or (isinstance(v, float) and v != v)
                             else (v if isinstance(v, str) else str(v)))
                            for v in col]
            else:
                fixed[c] = pd.to_numeric(col, errors='coerce')
        return pd.DataFrame(fixed, columns=self.columns)

    def fit(self, frame):
        self.ct.fit(self._prepare(frame))
        return self

    def transform(self, frame):
        return np.asarray(self.ct.transform(self._prepare(frame)), dtype=float)


# ------------------------------------------------- knowledge features (external prior)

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


def thermal_class(row):
    """-1 psychrophile, 0 mesophile, 1 thermophile, 2 hyperthermophile.

    From curated genus/phylum biology and species epithets; independent of labels."""
    f = row.get('features') or {}

    def s(v):
        return v.strip() if isinstance(v, str) else ''

    genus = s(f.get('genus'))
    phylum = s(f.get('phylum'))
    org = s(row.get('organism')).lower()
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
    elif c == 0.0 and any(e in org for e in COLD_EPITHET):
        c = -1.0
    return c


def know_frame(frame):
    """Append knowledge columns to a dense frame (rows, pairs or predict samples)."""
    import pandas as pd
    cols = list(frame.columns)
    genus = frame['genus'] if 'genus' in cols else pd.Series([None] * len(frame))
    phylum = frame['phylum'] if 'phylum' in cols else pd.Series([None] * len(frame))
    org = frame['identity_organism'] if 'identity_organism' in cols \
        else pd.Series([None] * len(frame))
    rows_like = [{'features': {'genus': gg, 'phylum': pp}, 'organism': oo}
                 for gg, pp, oo in zip(genus, phylum, org)]
    th = np.array([thermal_class(r) for r in rows_like], float)
    aa = {k: (frame[k].to_numpy(float) if k in cols else np.zeros(len(frame)))
          for k in ['aa_' + a for a in 'ACDEFGHIKLMNPQRSTVWY']}
    extra = pd.DataFrame({
        'know_thermal': th,
        'know_thermal_flag': (th != 0.).astype(float),
        'know_aliphatic': 100 * (aa['aa_A'] + 2.9 * aa['aa_V'] + 3.9 * (aa['aa_I'] + aa['aa_L'])),
        'know_proline': aa['aa_P'], 'know_glycine': aa['aa_G'], 'know_cys': aa['aa_C'],
        'know_aromatic': aa['aa_F'] + aa['aa_W'] + aa['aa_Y'],
        'know_iv': aa['aa_I'] + aa['aa_V'], 'know_ek': aa['aa_E'] + aa['aa_K'],
        'know_nq': aa['aa_N'] + aa['aa_Q'],
    })
    return pd.concat([frame.reset_index(drop=True), extra], axis=1)


# --------------------------------------------------------------------- kinds

def _lgbm(**over):
    import lightgbm as lgb
    return lgb, {**LGB_BASE, **over}


def _fit_boost(ctx, X, y, w, leaves=12):
    lgb, params = _lgbm(num_leaves=leaves)
    clf = lgb.LGBMClassifier(**params)
    clf.fit(X, outcome(y), sample_weight=w)
    return {'clf': clf}


def _fit_sk(ctx, X, y, w, kind='extra2'):
    from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
    cls = RandomForestClassifier if kind == 'forest' else ExtraTreesClassifier
    clf = cls(n_estimators=300, min_samples_leaf=5 if kind == 'extra5' else 2,
              max_features=.8, n_jobs=2, random_state=SEED)
    clf.fit(X, outcome(y), sample_weight=w)
    return {'clf': clf}


def _fit_reg(ctx, X, y, w, objective='l1'):
    lgb, params = _lgbm()
    clf = lgb.LGBMRegressor(objective=objective, **params)
    clf.fit(X, y, sample_weight=w)
    return {'clf': clf, 'y': y, 'w': w}


def _fit_cover(ctx, X, y, w):
    lgb, params = _lgbm()
    n, k = len(X), len(GRID)
    cand = np.tile(GRID, n)
    clf = lgb.LGBMClassifier(**params)
    clf.fit(np.column_stack([np.repeat(X, k, axis=0), cand]),
            (np.abs(cand - np.repeat(y, k)) <= 5.).astype(int),
            sample_weight=np.repeat(w, k))
    return {'clf': clf}


def _pseudo_records(pairs, min_votes=2):
    votes = defaultdict(lambda: defaultdict(float))
    exp_counts = Counter(p.get('experiment_id') for p in pairs)
    for p in pairs:
        t1, t2 = float(p['temperature_1']), float(p['temperature_2'])
        if t1 == t2:
            continue
        win = t1 if p['preferred'] == 1 else t2
        votes[p.get('experiment_id')][win] += 1.0 / max(exp_counts[p.get('experiment_id')], 1)
    out = []
    for exp, tv in votes.items():
        if sum(tv.values()) < min_votes:
            continue
        t_star = max(tv, key=tv.get)
        template = next(p for p in pairs if p.get('experiment_id') == exp)
        rec = dict(template)
        rec['best_temperature'] = float(t_star)
        out.append((rec, tv[t_star] / sum(tv.values())))
    return out


def _fit_pairs_aug(ctx, X, y, w):
    lgb, params = _lgbm()
    Xs, ys, ws = [X], [y], [w]
    pseudo = _pseudo_records(ctx['pairs'])
    if pseudo:
        prows = [r for r, _ in pseudo]
        pf = dense_frame(featurise(prows)).reindex(columns=ctx['columns'])
        Xs.append(ctx['enc'].transform(pf))
        ys.append(np.array([r['best_temperature'] for r in prows], float))
        ws.append(PSEUDO_WEIGHT * np.array([c for _, c in pseudo]))
    clf = lgb.LGBMClassifier(**params)
    clf.fit(np.vstack(Xs), outcome(np.concatenate(ys)), sample_weight=np.concatenate(ws))
    return {'clf': clf}


def _fit_ordinal(ctx, X, y, w, leaves=12, wt=None):
    lgb, params = _lgbm(num_leaves=leaves)
    n = len(X)
    Xa = np.column_stack([np.repeat(X, len(THRESHOLDS), axis=0), np.tile(THRESHOLDS, n)])
    ya = (np.repeat(y, len(THRESHOLDS)) > np.tile(THRESHOLDS, n)).astype(int)
    wa = np.repeat((wt if wt is not None else w) / len(THRESHOLDS), len(THRESHOLDS))
    pairs = ctx['pairs']
    if pairs:
        pf = dense_frame(featurise(pairs)).reindex(columns=ctx['columns'])
        mids = np.array([(float(p['temperature_1']) + float(p['temperature_2'])) / 2
                         for p in pairs])
        cnt = Counter(p.get('experiment_id') for p in pairs)
        winners = np.array([float(p['temperature_1']) if p['preferred'] == 1
                            else float(p['temperature_2']) for p in pairs])
        Xa = np.vstack([Xa, np.column_stack([ctx['enc'].transform(pf), mids])])
        ya = np.concatenate([ya, (winners > mids).astype(int)])
        wa = np.concatenate([wa, np.array([PAIR_WEIGHT / max(cnt[p.get('experiment_id')], 1)
                                           for p in pairs])])
    clf = lgb.LGBMClassifier(**params)
    clf.fit(Xa, ya, sample_weight=wa)
    return {'clf': clf}


def _fit_quant(ctx, X, y, w):
    lgb, params = _lgbm()
    qs = [.05, .15, .3, .45, .6, .75, .9]
    models = []
    for q in qs:
        m = lgb.LGBMRegressor(objective='quantile', alpha=q, **params)
        m.fit(X, y, sample_weight=w)
        models.append(m)
    return {'models': models, 'qs': qs}


# ------------------------------------------------------------- distributions

def _dist_mask(clf, X):
    p = np.zeros((len(X), len(MASKS)))
    raw = clf.predict_proba(X)
    for j, label in enumerate(clf.classes_):
        p[:, int(np.flatnonzero(MASKS == int(label))[0])] = raw[:, j]
    return p / np.maximum(p.sum(axis=1, keepdims=True), 1e-20)


def _dist_grid_scores_to_masks(s):
    v = np.zeros((len(s), len(MASKS)))
    for i, m in enumerate(MASKS):
        if m == 0:
            continue
        bits = np.flatnonzero(COVER[i] > 0)
        v[:, i] = s[:, bits[0]] if len(bits) == 1 else np.sqrt(s[:, bits[0]] * s[:, bits[1]])
    return v / np.maximum(v.sum(axis=1, keepdims=True), 1e-20)


def _dist_reg(model, X, bandwidth):
    pred = model['clf'].predict(X)
    y, w = model['y'], model['w']
    outcomes = outcome(y)
    counts = Counter(outcomes)
    kernel = np.exp(-.5 * ((pred[:, None] - y[None, :]) / bandwidth) ** 2)
    kernel *= w / np.sqrt([counts[m] for m in outcomes])
    p = np.zeros((len(pred), len(MASKS)))
    for i, m in enumerate(MASKS):
        p[:, i] = kernel[:, outcomes == m].sum(axis=1)
    return p / np.maximum(p.sum(axis=1, keepdims=True), 1e-20)


def _dist_cover(model, X):
    n, k = len(X), len(GRID)
    Xr = np.column_stack([np.repeat(X, k, axis=0), np.tile(GRID, n)])
    s = model['clf'].predict_proba(Xr)[:, 1].reshape(n, k)
    return _dist_grid_scores_to_masks(s)


def _dist_ordinal(model, X):
    n = len(X)
    Xr = np.column_stack([np.repeat(X, len(THRESHOLDS), axis=0), np.tile(THRESHOLDS, n)])
    proba = model['clf'].predict_proba(Xr)
    p1 = proba[:, list(model['clf'].classes_).index(1)]
    survival = np.minimum.accumulate(p1.reshape(n, len(THRESHOLDS)), axis=1)
    masses = -np.diff(np.column_stack([np.ones(n), survival, np.zeros(n)]), axis=1)
    p = np.zeros((n, len(MASKS)))
    for i, m in enumerate(MASKS):
        p[:, i] = masses[:, outcome(CENTERS) == m].sum(axis=1)
    return p / np.maximum(p.sum(axis=1, keepdims=True), 1e-20)


def _dist_quant(model, X):
    qs = np.array(model['qs'])
    preds = np.column_stack([m.predict(X) for m in model['models']])
    preds = np.sort(preds, axis=1)
    hit = np.zeros((len(preds), len(GRID)))
    for i in range(len(preds)):
        knots = np.concatenate([[preds[i, 0] - 30.], preds[i]])
        cdf_hi = np.interp(GRID + 5., knots, np.concatenate([[0.], qs]))
        cdf_lo = np.interp(GRID - 5., knots, np.concatenate([[0.], qs]))
        hit[i] = np.clip(cdf_hi - cdf_lo, 0., 1.)
    return _dist_grid_scores_to_masks(hit)


KINDS = ['boost7', 'boost15', 'extra2', 'forest', 'reg_mae', 'reg_rmse',
         'cover', 'pairs_aug', 'ordinal', 'ordinal_deep', 'know_ord_tail', 'quant']
REG_BANDWIDTHS = [4., 8., 12.]


def fit(rows, pairs, kind, ctx):
    if kind not in KINDS:
        raise ValueError(kind)
    y = np.array([r['best_temperature'] for r in rows], dtype=float)
    w = weights(y)
    if kind == 'boost7':
        return _fit_boost(ctx, ctx['X'], y, w, leaves=7)
    if kind == 'boost15':
        return _fit_boost(ctx, ctx['X'], y, w, leaves=15)
    if kind == 'extra2':
        return _fit_sk(ctx, ctx['X'], y, w, kind='extra2')
    if kind == 'forest':
        return _fit_sk(ctx, ctx['X'], y, w, kind='forest')
    if kind == 'reg_mae':
        return _fit_reg(ctx, ctx['X'], y, w, objective='l1')
    if kind == 'reg_rmse':
        return _fit_reg(ctx, ctx['X'], y, w, objective='l2')
    if kind == 'cover':
        return _fit_cover(ctx, ctx['X'], y, w)
    if kind == 'pairs_aug':
        return _fit_pairs_aug(ctx, ctx['X'], y, w)
    if kind == 'ordinal':
        return _fit_ordinal(ctx, ctx['X'], y, w, leaves=12)
    if kind == 'ordinal_deep':
        return _fit_ordinal(ctx, ctx['X'], y, w, leaves=24)
    if kind == 'know_ord_tail':
        aug = know_frame(ctx['frame'])
        enc2 = Encoder(aug).fit(aug)
        sub = dict(ctx, enc=enc2, columns=list(aug.columns), X=enc2.transform(aug))
        model = _fit_ordinal(sub, sub['X'], y, weights_tail(y), leaves=12)
        model['enc2'] = enc2
        return model
    if kind == 'quant':
        return _fit_quant(ctx, ctx['X'], y, w)
    raise ValueError(kind)


def distribution(model, rows, kind, bandwidth):
    if kind == 'know_ord_tail':
        X = model['enc2'].transform(know_frame(
            dense_frame(featurise(rows)).reindex(columns=model['columns'])))
        return _dist_ordinal(model, X)
    X = model['enc'].transform(dense_frame(featurise(rows)).reindex(columns=model['columns']))
    if kind.startswith('reg'):
        return _dist_reg(model, X, bandwidth)
    if kind == 'cover':
        return _dist_cover(model, X)
    if kind == 'quant':
        return _dist_quant(model, X)
    if kind.startswith('ordinal'):
        return _dist_ordinal(model, X)
    return _dist_mask(model['clf'], X)


# ---------------------------------------------------------------- policy

def _greedy(preds, y, steps=6):
    chosen, combined, best = [], np.zeros_like(preds[0]), -1.0
    for _ in range(steps):
        scores = [utility(y, (combined + p) / (len(chosen) + 1)) for p in preds]
        winner = int(np.argmax(scores))
        if scores[winner] < best + 1e-5:
            break
        best, chosen = scores[winner], chosen + [winner]
        combined = combined + preds[winner]
    w = np.zeros(len(preds))
    for i, c in Counter(chosen).items():
        w[i] = c / len(chosen)
    return w, best


def _mix_util(preds, w, y):
    mix = np.tensordot(w, np.stack(preds), axes=(0, 0))
    return utility(y, mix / np.maximum(mix.sum(axis=1, keepdims=True), 1e-20))


def _weight_ascent(preds, w, y, deltas=(-.2, -.1, -.05, .05, .1, .2)):
    """Coordinate ascent on mixture weights, maximizing inner official utility."""
    w = w.copy()
    best = _mix_util(preds, w, y)
    for _ in range(8):
        improved = False
        for i in range(len(preds)):
            for d in deltas:
                w2 = w.copy()
                w2[i] = max(w2[i] + d, 0.0)
                if w2.sum() <= 1e-9:
                    continue
                u = _mix_util(preds, w2, y)
                if u > best + 1e-6:
                    best, w, improved = u, w2, True
        if not improved:
            break
    return w / max(w.sum(), 1e-9), best


def recommendations(p):
    p = p.copy()
    chosen = []
    used = np.zeros((len(p), len(GRID)), dtype=bool)
    for _ in range(3):
        gains = np.sum(p[:, :, None] * COVER[None, :, :], axis=1)
        gains[used] = -1
        idx = gains.argmax(axis=1)
        chosen.append(GRID[idx])
        used[np.arange(len(p)), idx] = True
        p *= 1 - COVER[:, idx].T
    return np.array(chosen).T


def utility(y, p):
    pred = recommendations(p)
    hit = np.abs(pred-y[:, None]) <= 5.
    hit = np.maximum.accumulate(hit, axis=1)
    return float(np.average(np.sum(hit * np.array([.5, .25, .25]), axis=1), weights=weights(y)))


# ------------------------------------------------------------------- training

def train(optimal_data, pairwise_data):
    from sklearn.model_selection import GroupKFold
    rows = [r for r in optimal_data if r.get('best_temperature') is not None]
    if not rows:
        raise ValueError('At least one labelled training record is required')
    y = np.array([r['best_temperature'] for r in rows], dtype=float)
    groups = np.array([r['paper_id'] for r in rows])
    if len(set(groups)) < 2 or len(set(outcome(y))) < 2:
        prior = np.array([np.sum(weights(y)[outcome(y) == m]) for m in MASKS])
        return {'prior': prior / prior.sum()}

    pairs = [r for r in pairwise_data if r.get('temperature_1') is not None]
    feats = featurise(rows)
    frame = dense_frame(feats)
    enc = Encoder(frame).fit(frame)
    X_all = enc.transform(frame)

    candidates = [(k, bw) for k in KINDS
                  for bw in (REG_BANDWIDTHS if k.startswith('reg') else [None])]
    predictions = [np.zeros((len(rows), len(MASKS))) for _ in candidates]
    # Architecture and mixture weights are selected inside train, on paper-disjoint
    # inner folds. Outer test labels are never accessible. Per-group overrides and
    # distribution sharpening were evaluated on inner OOF and rejected: routed by the
    # predicted group they lose 2+ points (src/research/experiments/mixture_sim.py).
    for tr, va in GroupKFold(n_splits=min(4, len(set(groups)))).split(y, groups=groups):
        train_rows = [rows[i] for i in tr]
        valid_rows = [rows[i] for i in va]
        held = set(groups[va])
        train_pairs = [r for r in pairs if r['paper_id'] not in held]
        ctx = {'X': X_all[tr], 'columns': list(frame.columns), 'enc': enc,
               'pairs': train_pairs, 'frame': frame.iloc[tr].reset_index(drop=True)}
        for kind in KINDS:
            model = fit(train_rows, train_pairs, kind, ctx)
            model['enc'], model['columns'] = enc, list(frame.columns)
            for i, (k, bandwidth) in enumerate(candidates):
                if k == kind:
                    predictions[i][va] = distribution(model, valid_rows, k, bandwidth)

    w, _ = _greedy(predictions, y)
    w, _ = _weight_ascent(predictions, w, y)
    best_score = _mix_util(predictions, w, y)
    print('  policy: weights', {candidates[i][0]: round(float(x), 2)
                                for i, x in enumerate(w) if x > 1e-6},
          '| inner score:', round(100*best_score, 2), flush=True)

    trained = {}
    used_kinds = {candidates[i][0] for i, x in enumerate(w) if x > 1e-6}
    full = {'X': X_all, 'columns': list(frame.columns), 'enc': enc, 'pairs': pairs,
            'frame': frame}
    for kind in used_kinds:
        trained[kind] = fit(rows, pairs, kind, full)
        trained[kind]['enc'], trained[kind]['columns'] = enc, list(frame.columns)
    return {'models': trained,
            'weights': {i: float(x) for i, x in enumerate(w) if x > 1e-6},
            'enc': enc, 'columns': list(frame.columns)}


def predict(model, sample):
    if 'prior' in model:
        return recommendations(model['prior'][None, :])[0].tolist()
    rows = [sample]
    idx = sorted(model['weights'])                       # candidate indices with weight
    preds = np.stack([distribution(model['models'][candidates[i][0]], rows,
                                   candidates[i][0], candidates[i][1])
                      for i in idx])
    w = np.array([model['weights'][i] for i in idx])
    w = w / w.sum()
    mix = np.tensordot(w, preds, axes=(0, 0))
    return recommendations(mix)[0].tolist()


candidates = [(k, bw) for k in KINDS
              for bw in (REG_BANDWIDTHS if k.startswith('reg') else [None])]
