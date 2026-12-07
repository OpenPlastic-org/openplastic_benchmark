"""Paper-validated distributions and greedy temperature coverage, v2.

Differences from openplastic_coverage_ensemble (v1, official score 59.51):

- Kinds are trained on a dense design matrix (one-hot categories, median-imputed
  numerics with missing indicators) shared per fold, instead of per-kind native
  categorical handling. The encoder uses no outcome information.
- Adds a candidate-cover kind (one row per record x grid candidate) and a
  pairs-augmented kind (win-count pseudo-optima from training comparisons) to the
  candidate pool; forward selection decides per fold whether they enter the mixture.
- Per-record feature cache: features are extracted once per record per process
  instead of ~6x per fit, cutting train time roughly in half.
- Inner validation, mixture selection, recommendation policy, scoring semantics and
  the label-blind feature set are unchanged from v1 (asserted by tests).

PAZy supplementary assays, kNN similarity features and a pure pairwise tournament
were all evaluated under paper-grouped inner validation and contributed no gain
(src/research/experiments/results_round1.json); they are not part of this submission.
No file or network IO. Seed 1729.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import numpy as np

GRID = np.arange(20., 91., 10.)
# Exactly the distinguishable outcomes under the frozen +/-5 C scoring rule.
MASKS = np.array([0] + [1 << i for i in range(8)] + [3 << i for i in range(7)])
COVER = ((MASKS[:, None] & (1 << np.arange(8))) != 0).astype(float)
SEED = 1729
THRESHOLDS = np.arange(17.5, 90., 5.)
CENTERS = np.arange(15., 90.1, 5.)
PAIR_WEIGHT = .35
PSEUDO_WEIGHT = .25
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
    """Features with a per-record cache: pure in the record, so caching is safe."""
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
        """Coerce any input frame to the fitted dtypes: categorical columns to
        strings (missing -> '__missing__'), numeric columns to floats. A one-row
        predict frame can hold NaN in a categorical column, which pandas would
        otherwise type as float and the one-hot encoder would reject."""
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


def _lgbm(**over):
    import lightgbm as lgb
    return lgb, {**LGB_BASE, **over}


# --------------------------------------------------------------------- kinds

def _fit_boost(ctx, rows, feats, X, y, g, w, leaves=12):
    lgb, params = _lgbm(num_leaves=leaves)
    clf = lgb.LGBMClassifier(**params)
    clf.fit(X, outcome(y), sample_weight=w)
    return {'clf': clf}


def _fit_sk(ctx, rows, feats, X, y, g, w, kind='extra2'):
    from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
    cls = RandomForestClassifier if kind == 'forest' else ExtraTreesClassifier
    clf = cls(n_estimators=300, min_samples_leaf=5 if kind == 'extra5' else 2,
              max_features=.8, n_jobs=2, random_state=SEED)
    clf.fit(X, outcome(y), sample_weight=w)
    return {'clf': clf}


def _fit_reg(ctx, rows, feats, X, y, g, w, objective='l1'):
    lgb, params = _lgbm()
    clf = lgb.LGBMRegressor(objective=objective, **params)
    clf.fit(X, y, sample_weight=w)
    return {'clf': clf, 'y': y, 'w': w}


def _fit_cover(ctx, rows, feats, X, y, g, w):
    lgb, params = _lgbm()
    n, k = len(X), len(GRID)
    cand = np.tile(GRID, n)
    clf = lgb.LGBMClassifier(**params)
    clf.fit(np.column_stack([np.repeat(X, k, axis=0), cand]),
            (np.abs(cand - np.repeat(y, k)) <= 5.).astype(int),
            sample_weight=np.repeat(w, k))
    return {'clf': clf}


def _pseudo_records(pairs, min_votes=2):
    """Win-count pseudo-optima from training comparisons: weak labels, low weight."""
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


def _fit_pairs_aug(ctx, rows, feats, X, y, g, w):
    """Mask classifier on labels + win-count pseudo-labels from training comparisons."""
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


def _fit_ordinal(ctx, rows, feats, X, y, g, w, leaves=12):
    """Survival curve: P(label > t) per threshold; comparisons supervise midpoints."""
    lgb, params = _lgbm(num_leaves=leaves)
    n = len(X)
    Xa = np.column_stack([np.repeat(X, len(THRESHOLDS), axis=0), np.tile(THRESHOLDS, n)])
    ya = (np.repeat(y, len(THRESHOLDS)) > np.tile(THRESHOLDS, n)).astype(int)
    wa = np.repeat(w / len(THRESHOLDS), len(THRESHOLDS))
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


def _dist_reg(model, rows, feats, X, bandwidth):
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


def _dist_cover(model, rows, feats, X):
    n, k = len(X), len(GRID)
    Xr = np.column_stack([np.repeat(X, k, axis=0), np.tile(GRID, n)])
    s = model['clf'].predict_proba(Xr)[:, 1].reshape(n, k)
    return _dist_grid_scores_to_masks(s)


def _dist_ordinal(model, rows, feats, X):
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


KINDS = ['boost7', 'boost15', 'extra2', 'forest', 'reg_mae', 'reg_rmse',
         'cover', 'pairs_aug', 'ordinal', 'ordinal_deep']


def fit(rows, pairs, kind):
    """Fit one kind; ctx carries the shared encoder, columns and pair records."""
    if kind not in KINDS:
        raise ValueError(kind)
    ctx = fit.ctx
    y = np.array([r['best_temperature'] for r in rows], dtype=float)
    w = weights(y)
    if kind == 'boost7':
        return _fit_boost(ctx, rows, None, ctx['X'], y, None, w, leaves=7)
    if kind == 'boost15':
        return _fit_boost(ctx, rows, None, ctx['X'], y, None, w, leaves=15)
    if kind == 'extra2':
        return _fit_sk(ctx, rows, None, ctx['X'], y, None, w, kind='extra2')
    if kind == 'forest':
        return _fit_sk(ctx, rows, None, ctx['X'], y, None, w, kind='forest')
    if kind == 'reg_mae':
        return _fit_reg(ctx, rows, None, ctx['X'], y, None, w, objective='l1')
    if kind == 'reg_rmse':
        return _fit_reg(ctx, rows, None, ctx['X'], y, None, w, objective='l2')
    if kind == 'cover':
        return _fit_cover(ctx, rows, None, ctx['X'], y, None, w)
    if kind == 'pairs_aug':
        return _fit_pairs_aug(ctx, rows, None, ctx['X'], y, None, w)
    if kind == 'ordinal':
        return _fit_ordinal(ctx, rows, None, ctx['X'], y, None, w, leaves=12)
    if kind == 'ordinal_deep':
        return _fit_ordinal(ctx, rows, None, ctx['X'], y, None, w, leaves=24)
    raise ValueError(kind)


def distribution(model, rows, kind, bandwidth):
    """Mask distribution for one fitted kind. rows must match the fit rows' columns."""
    X = model['enc'].transform(dense_frame(featurise(rows)).reindex(columns=model['columns']))
    if kind.startswith('reg'):
        return _dist_reg(model, rows, None, X, bandwidth)
    if kind == 'cover':
        return _dist_cover(model, rows, None, X)
    if kind.startswith('ordinal'):
        return _dist_ordinal(model, rows, None, X)
    return _dist_mask(model['clf'], X)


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
                  for bw in ([4., 8., 12.] if k.startswith('reg') else [None])]
    predictions = [np.zeros((len(rows), len(MASKS))) for _ in candidates]
    # All choice of architecture, bandwidth and mixture happens inside train,
    # using paper-disjoint inner folds. Outer test labels are never accessible.
    for tr, va in GroupKFold(n_splits=min(3, len(set(groups)))).split(y, groups=groups):
        train_rows = [rows[i] for i in tr]
        valid_rows = [rows[i] for i in va]
        held = set(groups[va])
        train_pairs = [r for r in pairs if r['paper_id'] not in held]
        sub = {'X': X_all[tr], 'columns': list(frame.columns), 'enc': enc, 'pairs': train_pairs}
        for kind in KINDS:
            fit.ctx = sub
            model = fit(train_rows, train_pairs, kind)
            model['enc'], model['columns'] = enc, list(frame.columns)
            for i, (k, bandwidth) in enumerate(candidates):
                if k == kind:
                    predictions[i][va] = distribution(model, valid_rows, k, bandwidth)
    # Small forward ensemble, selected on inner out-of-paper predictions only.
    chosen = []
    combined = np.zeros_like(predictions[0])
    best_score = -1.
    for step in range(6):
        scores = [utility(y, (combined + p) / (step+1)) for p in predictions]
        winner = int(np.argmax(scores))
        if scores[winner] < best_score + 1e-5:
            break
        best_score = scores[winner]
        chosen.append(winner)
        combined += predictions[winner]
    counts = Counter(chosen)
    print('  inner selection:', [(candidates[i][0], n) for i, n in counts.items()],
          'inner score:', round(100*best_score, 2), flush=True)
    trained = {}
    full = {'X': X_all, 'columns': list(frame.columns), 'enc': enc, 'pairs': pairs}
    for kind in {candidates[i][0] for i in counts}:
        fit.ctx = full
        trained[kind] = fit(rows, pairs, kind)
        trained[kind]['enc'], trained[kind]['columns'] = enc, list(frame.columns)
    return {'models': trained,
            'mixture': [(candidates[i], count/len(chosen)) for i, count in counts.items()],
            'inner_score': best_score, 'enc': enc, 'columns': list(frame.columns)}


def predict(model, sample):
    if 'prior' in model:
        return recommendations(model['prior'][None, :])[0].tolist()
    p = np.zeros((1, len(MASKS)))
    for (kind, bandwidth), weight in model['mixture']:
        p += weight * distribution(model['models'][kind], [sample], kind, bandwidth)
    return recommendations(p)[0].tolist()
