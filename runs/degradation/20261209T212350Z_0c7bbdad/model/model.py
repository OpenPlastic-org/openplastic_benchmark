"""Sequence + polymer regression with training-paper-only automatic selection.

The evaluator calls ``train`` once per fold with all three endpoints together. This
model keeps endpoint identity and fits one nested-selection ensemble per endpoint, so
mass loss, depolymerization and conversion never share labels. ``predict`` answers the
endpoint requested by the evaluator; the endpoint is a task selector, not a sample
feature.
"""
from collections import Counter
from functools import lru_cache
import numpy as np
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

SEED = 2026
AA = 'ACDEFGHIKLMNPQRSTVWY'
CANDIDATES = ('prior', 'ridge_10', 'ridge_100', 'extra_3', 'extra_12',
              'boost_7', 'boost_15')


@lru_cache(maxsize=4096)
def sequence_vector(sequence):
    seq = ''.join(a for a in sequence.upper() if a in AA)
    c = Counter(seq)
    n = len(seq)
    composition = [np.log1p(n)] + [c[a] / max(n, 1) for a in AA]
    di = np.zeros(64)
    for a, b in zip(seq, seq[1:]):
        di[(AA.index(a) * 20 + AA.index(b)) % 64] += 1
    if n > 1:
        di /= n - 1
    return np.array(composition + di.tolist())


def raw_features(rows):
    x = np.array([np.concatenate([sequence_vector(r['enzyme_sequence']),
          np.array([np.nan if v is None else float(v)
                    for v in r['sequence_embedding']])]) for r in rows])
    cat = np.array([[r['polymer'], r.get('polymer_class') or '<missing>']
                    for r in rows], dtype=object)
    return x, cat


def fit_encoder(rows):
    raw, cat = raw_features(rows)
    cols = np.flatnonzero(np.any(np.isfinite(raw), axis=0))
    medians = np.nanmedian(raw[:, cols], axis=0)
    encoder = {'columns': cols, 'medians': medians,
               'polymer': OneHotEncoder(handle_unknown='ignore',
                                        sparse_output=False),
               'scale': StandardScaler()}
    missing = ~np.isfinite(raw[:, cols])
    x = np.concatenate([np.where(missing, medians, raw[:, cols]), missing], axis=1)
    x = encoder['scale'].fit_transform(x)
    return encoder, np.hstack([x, encoder['polymer'].fit_transform(cat)])


def transform(encoder, rows):
    raw, cat = raw_features(rows)
    x = raw[:, encoder['columns']]
    missing = ~np.isfinite(x)
    x = np.concatenate([np.where(missing, encoder['medians'], x), missing], axis=1)
    return np.hstack([encoder['scale'].transform(x),
                      encoder['polymer'].transform(cat)])


def fit_candidate(name, x, y):
    if name == 'prior':
        return float(np.median(y))
    if name.startswith('ridge'):
        model = Ridge(alpha=float(name.split('_')[1]), solver='svd')
    elif name.startswith('extra'):
        model = ExtraTreesRegressor(
            n_estimators=128, min_samples_leaf=int(name.split('_')[1]),
            max_features=.8, n_jobs=1, random_state=SEED)
    else:
        model = HistGradientBoostingRegressor(
            loss='absolute_error', max_iter=150, learning_rate=.05,
            max_leaf_nodes=int(name.split('_')[1]), min_samples_leaf=15,
            l2_regularization=10, early_stopping=False, random_state=SEED)
    model.fit(x, y)
    return model


def predict_candidate(model, x):
    return (np.full(len(x), model) if isinstance(model, float)
            else np.clip(model.predict(x), 0, 100))


def _train_endpoint(records):
    """Fit one endpoint's nested-selection ensemble; no endpoint labels are mixed."""
    if not records:
        raise ValueError('No training records')
    y = np.array([r['degradation_percent'] for r in records], float)
    groups = np.array([r['paper_id'] for r in records])
    count = len(set(groups))
    oof = np.zeros((len(CANDIDATES), len(records)))
    fold_audit = []
    with threadpool_limits(limits=1):
        if count >= 3:
            for fit, val in GroupKFold(n_splits=3).split(y, groups=groups):
                proper = [records[i] for i in fit]
                validation = [records[i] for i in val]
                encoder, x = fit_encoder(proper)
                xval = transform(encoder, validation)
                fold_audit.append({
                    'training_papers': sorted(set(groups[fit])),
                    'validation_papers': sorted(set(groups[val])),
                })
                for j, name in enumerate(CANDIDATES):
                    oof[j, val] = predict_candidate(
                        fit_candidate(name, x, y[fit]), xval)
            errors = np.mean(np.abs(oof - y), axis=1)
            order = np.argsort(errors, kind='stable')
            first, second = map(int, order[:2])
            # Blend chosen only from predictions held out within the training fold.
            weights = [1., .75, .5, .25, 0.]
            loss = [float(np.mean(np.abs(
                w * oof[first] + (1 - w) * oof[second] - y))) for w in weights]
            weight = weights[int(np.argmin(loss))]
            selection = {
                'candidate_mae': dict(zip(CANDIDATES, map(float, errors))),
                'blend_mae': min(loss), 'weight': weight,
                'inner_folds': fold_audit,
            }
        else:
            first = second = 0
            weight = 1.
            selection = {'fallback': 'fewer_than_three_training_papers',
                         'inner_folds': []}
        encoder, x = fit_encoder(records)
        models = [fit_candidate(CANDIDATES[first], x, y)]
        if weight != 1:
            models.append(fit_candidate(CANDIDATES[second], x, y))
    return {'encoder': encoder, 'models': models, 'weight': weight,
            'selection': selection,
            'selected': [CANDIDATES[first]] +
                        ([CANDIDATES[second]] if weight != 1 else [])}


def train(records, pairwise_data=None):
    """Fit one endpoint-aware ensemble on this fold's records.

    ``records`` contains all endpoints; each row carries ``endpoint``. The endpoint is
    used only to route the fit, never as a feature.
    """
    by_endpoint = {}
    for r in records:
        by_endpoint.setdefault(str(r.get('endpoint') or 'endpoint'), []).append(r)
    if not by_endpoint:
        raise ValueError('No training records')
    models = {endpoint: _train_endpoint(rows)
              for endpoint, rows in sorted(by_endpoint.items())}
    return {
        'task': 'degradation',
        'endpoints': sorted(models),
        'models': models,
        'selection': {endpoint: item['selection']
                      for endpoint, item in models.items()},
        'selected': {endpoint: item['selected']
                     for endpoint, item in models.items()},
        'n_train_records': {endpoint: len(rows)
                            for endpoint, rows in sorted(by_endpoint.items())},
    }


def predict_batch(model, records, endpoint):
    with threadpool_limits(limits=1):
        fitted = model['models'].get(str(endpoint))
        if fitted is None:
            raise ValueError(f'unknown degradation endpoint {endpoint!r}')
        x = transform(fitted['encoder'], records)
        p = predict_candidate(fitted['models'][0], x)
        if len(fitted['models']) > 1:
            p = (fitted['weight'] * p +
                 (1 - fitted['weight']) *
                 predict_candidate(fitted['models'][1], x))
    return np.clip(p, 0, 100)


def predict(model, sample, endpoint=None):
    if endpoint is None and len(model.get('models', {})) == 1:
        endpoint = next(iter(model['models']))
    if endpoint is None:
        raise ValueError('endpoint is required for a multi-endpoint degradation model')
    return float(predict_batch(model, [sample], endpoint)[0])
