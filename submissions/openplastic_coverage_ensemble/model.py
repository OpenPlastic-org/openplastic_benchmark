"""Paper-validated distributions and greedy temperature coverage. No file/network IO."""
from __future__ import annotations

from collections import Counter
import numpy as np

GRID = np.arange(20., 91., 10.)
# Exactly the distinguishable outcomes under the frozen +/-5 C scoring rule.
MASKS = np.array([0] + [1 << i for i in range(8)] + [3 << i for i in range(7)])
COVER = ((MASKS[:, None] & (1 << np.arange(8))) != 0).astype(float)
SEED = 1729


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


def encoder(rows):
    values = [features(r) for r in rows]
    names = sorted({k for r in values for k in r})
    cats = [k for k in names if any(isinstance(r.get(k), str) for r in values)]
    return names, cats


def encode(rows, enc):
    import pandas as pd
    names, cats = enc
    values = [features(r) for r in rows]
    data = {}
    for k in names:
        if k in cats:
            data[k] = [str(r[k]) if r.get(k) is not None else '__missing__' for r in values]
        else:
            data[k] = [float(r[k]) if isinstance(r.get(k), (float, int)) else np.nan for r in values]
    return pd.DataFrame(data, columns=names)


def dense_encoder(frame, cats):
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    num = [c for c in frame.columns if c not in cats]
    enc = ColumnTransformer([('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cats),
                             ('num', make_pipeline(SimpleImputer(strategy='median', add_indicator=True, keep_empty_features=True)), num)])
    return enc


def lgb_frame(frame, cats, fitted, fitting=False):
    import pandas as pd
    if fitting:
        fitted['categories'] = {c: sorted(frame[c].unique()) for c in cats}
    frame = frame.copy()
    for c in cats:
        frame[c] = pd.Categorical(frame[c], categories=fitted['categories'][c])
    return frame


def fit(rows, pairs, kind):
    import lightgbm as lgb
    from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
    y = np.array([r['best_temperature'] for r in rows], dtype=float)
    enc = encoder(rows)
    x = encode(rows, enc)
    w = weights(y)
    base = dict(n_estimators=350, num_leaves=12, learning_rate=.035, reg_lambda=5.,
                min_child_samples=10, colsample_bytree=.85, random_state=SEED, n_jobs=2, verbosity=-1)
    fitted = {'kind': kind, 'enc': enc}
    if kind.startswith('boost'):
        base['num_leaves'] = int(kind[5:])
        clf = lgb.LGBMClassifier(**base)
        z = lgb_frame(x, enc[1], fitted, fitting=True)
        clf.fit(z, outcome(y), sample_weight=w, categorical_feature=enc[1])
    elif kind in ['extra2', 'extra5', 'forest']:
        transform = dense_encoder(x, enc[1])
        z = transform.fit_transform(x)
        fitted['transform'] = transform
        cls = RandomForestClassifier if kind == 'forest' else ExtraTreesClassifier
        clf = cls(n_estimators=300, min_samples_leaf=5 if kind == 'extra5' else 2,
                  max_features=.8, n_jobs=2, random_state=SEED)
        clf.fit(z, outcome(y), sample_weight=w)
    elif kind in ['reg_mae', 'reg_rmse']:
        clf = lgb.LGBMRegressor(objective='l1' if kind == 'reg_mae' else 'l2', **base)
        clf.fit(lgb_frame(x, enc[1], fitted, fitting=True), y, categorical_feature=enc[1], sample_weight=w)
        fitted['targets'] = y
        fitted['target_weights'] = w
    elif kind == 'ordinal':
        # A higher temperature winning is weak evidence that the optimum lies
        # above the midpoint. Direct labels supply exact ordinal supervision.
        augmented, labels, ws = [], [], []
        thresholds = np.arange(17.5, 90., 5.)
        for r, target, weight in zip(rows, y, w):
            for t in thresholds:
                aug = dict(r, features=dict(r.get('features', {}), candidate_threshold=float(t)))
                augmented.append(aug); labels.append(int(target > t)); ws.append(weight / len(thresholds))
        count = Counter(r.get('experiment_id') for r in pairs)
        for r in pairs:
            a, b = r['temperature_1'], r['temperature_2']
            if a == b:
                continue
            augmented.append(dict(r, features=dict(r.get('features', {}), candidate_threshold=(a+b)/2)))
            labels.append(int((a > b) == (r['preferred'] == 1)))
            ws.append(.35 / count[r.get('experiment_id')])
        enc = encoder(augmented); fitted['enc'] = enc
        clf = lgb.LGBMClassifier(**base)
        clf.fit(lgb_frame(encode(augmented, enc), enc[1], fitted, fitting=True), labels, categorical_feature=enc[1], sample_weight=ws)
    else:
        raise ValueError(kind)
    fitted['model'] = clf
    return fitted


def distribution(model, rows, bandwidth=8.):
    kind = model['kind']
    x = encode(rows, model['enc'])
    clf = model['model']
    p = np.zeros((len(rows), len(MASKS)))
    if kind.startswith('reg'):
        pred = clf.booster_.predict(lgb_frame(x, model['enc'][1], model), num_threads=2)
        y = model['targets']
        kernel = np.exp(-.5 * ((pred[:, None]-y[None, :])/bandwidth)**2)
        # A tempered training prior avoids assigning arbitrary mass to unobserved temperatures.
        counts = Counter(outcome(y))
        kernel *= model['target_weights'] / np.sqrt([counts[m] for m in outcome(y)])
        for i, m in enumerate(MASKS):
            p[:, i] = kernel[:, outcome(y) == m].sum(axis=1)
    elif kind == 'ordinal':
        thresholds = np.arange(17.5, 90., 5.)
        augmented = [dict(r, features=dict(r.get('features', {}), candidate_threshold=float(t)))
                     for r in rows for t in thresholds]
        survival = clf.booster_.predict(lgb_frame(encode(augmented, model['enc']), model['enc'][1], model), num_threads=2).reshape(len(rows), -1)
        survival = np.minimum.accumulate(survival, axis=1)
        masses = -np.diff(np.column_stack([np.ones(len(rows)), survival, np.zeros(len(rows))]), axis=1)
        centers = np.arange(15., 90.1, 5.)
        for i, m in enumerate(MASKS):
            p[:, i] = masses[:, outcome(centers) == m].sum(axis=1)
    else:
        if 'transform' in model:
            x = model['transform'].transform(x)
        if kind.startswith('boost'):
            raw = clf.booster_.predict(lgb_frame(x, model['enc'][1], model), num_threads=2)
            if raw.ndim == 1:
                raw = np.column_stack([1-raw, raw])
        else:
            raw = clf.predict_proba(x)
        for j, label in enumerate(clf.classes_):
            p[:, int(np.flatnonzero(MASKS == int(label))[0])] = raw[:, j]
    if not np.isfinite(p).all() or (p < 0).any():
        raise ValueError('Invalid outcome probabilities')
    return p / np.maximum(p.sum(axis=1, keepdims=True), 1e-20)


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


KINDS = ['boost7', 'boost15', 'extra2', 'extra5', 'forest', 'reg_mae', 'reg_rmse', 'ordinal']


def train(optimal_data, pairwise_data):
    from sklearn.model_selection import GroupKFold
    rows = [r for r in optimal_data if r.get('best_temperature') is not None]
    if not rows:
        raise ValueError('At least one labelled training record is required')
    y = np.array([r['best_temperature'] for r in rows], dtype=float)
    groups = np.array([r['paper_id'] for r in rows])
    if len(set(groups)) < 2 or len(set(outcome(y))) < 2:
        prior = np.array([np.sum(weights(y)[outcome(y)==m]) for m in MASKS])
        return {'prior': prior / prior.sum()}
    candidates = [(k, bw) for k in KINDS for bw in ([4., 8., 12.] if k.startswith('reg') else [8.])]
    predictions = [np.zeros((len(rows), len(MASKS))) for _ in candidates]
    # All choice of architecture, bandwidth and mixture happens inside train,
    # using paper-disjoint inner folds. Outer test labels are never accessible.
    for tr, va in GroupKFold(n_splits=min(3, len(set(groups)))).split(y, groups=groups):
        train_rows = [rows[i] for i in tr]
        valid_rows = [rows[i] for i in va]
        held = set(groups[va])
        train_pairs = [r for r in pairwise_data if r['paper_id'] not in held]
        for kind in KINDS:
            model = fit(train_rows, train_pairs, kind)
            for i, (k, bandwidth) in enumerate(candidates):
                if k == kind:
                    predictions[i][va] = distribution(model, valid_rows, bandwidth)
    # Small forward ensemble, selected on inner out-of-paper predictions only.
    chosen = []
    combined = np.zeros_like(predictions[0])
    best_score = -1.
    for step in range(5):
        scores = [utility(y, (combined + p)/(step+1)) for p in predictions]
        winner = int(np.argmax(scores))
        if scores[winner] < best_score + 1e-5:
            break
        best_score = scores[winner]
        chosen.append(winner)
        combined += predictions[winner]
    counts = Counter(chosen)
    print('  inner selection:', [(candidates[i], n) for i,n in counts.items()],
          'inner score:', round(100*best_score, 2), flush=True)
    trained = {candidates[i][0]: None for i in counts}
    for kind in trained:
        trained[kind] = fit(rows, pairwise_data, kind)
    return {'models': trained, 'mixture': [(candidates[i], count/len(chosen)) for i,count in counts.items()],
            'inner_score': best_score, 'cache': {}}


def predict(model, sample):
    if 'prior' in model:
        return recommendations(model['prior'][None, :])[0].tolist()
    p = np.zeros((1, len(MASKS)))
    for (kind, bandwidth), weight in model['mixture']:
        p += weight * distribution(model['models'][kind], [sample], bandwidth)
    return recommendations(p)[0].tolist()
