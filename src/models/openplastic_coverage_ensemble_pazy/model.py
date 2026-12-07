"""Coverage ensemble for dataset v1.0.1 + PAZy supplementary supervision.

Base: OpenPlastic-CoverageEnsemble-v1.0.1 (12-kind candidate pool, greedy forward
selection + coordinate ascent on continuous mixture weights inside train(), all
validated on paper-disjoint inner out-of-fold predictions). This variant feeds the
SAME algorithm with additional supervision derived from the dataset's own
supplementary PAZY assays (dataset/v1.0.1/pazy_assays.jsonl):

- Series optima: for a PAZY protein assayed at >= 3 distinct temperatures within one
  paper and one (metric_type, unit), the temperature of the highest reported activity
  becomes a pseudo-optimum label row (weight 0.2) attached to benchmark training rows
  of the same paper. This mirrors the benchmark's own B_sweep labelling.
- Series preferences: for >= 2 distinct temperatures, higher-activity-beats-lower
  enters the ordinal kinds' midpoint supervision, one experiment per protein series,
  so each protein's total pairwise influence is capped by the same normalization as
  benchmark comparisons.

Leakage controls (identical inside the inner CV used for policy selection):
- A PAZY item is usable only when its doi_normalized matches the DOI of a row of the
  CURRENT training partition (outer train() scope, then re-filtered per inner split),
  so held-out papers' PAZY records are excluded without the model ever seeing fold
  structure. PAZY records carry no enzyme sequences and no organism, and the dataset
  publisher already archived every PAZY assay sharing (DOI, polymer family) with
  OpenPlastic (6,251 archived; 0 confirmed cross-source duplicates), so the only join
  is cross-family evidence within the same paper.
- PAZY assay temperatures are never treated as optima; only multi-temperature
  activity series produce labels. No benchmark file other than pazy_assays.jsonl is
  read; if it is missing the model reduces exactly to the base behaviour.

Everything else (kinds, policy, scoring semantics, label-blind features, seed 1729)
is unchanged from OpenPlastic-CoverageEnsemble-v1.0.1.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import json as _json
from pathlib import Path as _Path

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

# ------------------------------------------------- PAZy supplementary supervision
# Auxiliary supervision from the dataset's own supplementary PAZY assays. Read-only,
# label-free derivation; DOI-filtered to the current training partition at every
# scope (outer train and each inner policy fold). Missing file -> base behaviour.
PAZY_JSON = _Path(__file__).resolve().parents[2] / 'dataset' / 'v1.0.1' / 'pazy_assays.jsonl'
PAZY_USE_PAIRS = True        # series preference pairs -> ordinal midpoint rows
PAZY_USE_PSEUDO = True       # series activity peaks -> pseudo-optimum label rows
PAZY_PSEUDO_WEIGHT = .2      # pseudo-optimum row weight (x the source row's weight)
PAZY_KINDS = {'ordinal', 'ordinal_deep', 'know_ord_tail'}
_PAZY_CACHE: tuple | None = None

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


# ------------------------------------------------------- PAZy supervision helpers

def _norm_doi(doi):
    return (doi or '').strip().lower()


def _pazy_series():
    """(optima, prefs) derived only from pazy_assays.jsonl. No benchmark labels.

    Group assays by (protein_id, doi); within one (metric_type, unit) take the mean
    of replicate values per temperature; >= 3 distinct temperatures yield a peak
    label, >= 2 yield pairwise preferences (higher activity wins)."""
    global _PAZY_CACHE
    if _PAZY_CACHE is not None:
        return _PAZY_CACHE
    optima, prefs = [], []
    try:
        lines = PAZY_JSON.read_text().splitlines()
    except OSError:
        lines = []
    series = defaultdict(lambda: defaultdict(dict))
    for line in lines:
        try:
            r = _json.loads(line)
        except _json.JSONDecodeError:
            continue
        a = (r.get('data') or {}).get('assay') or {}
        t = (a.get('conditions') or {}).get('temperature_c')
        if t is None:
            continue
        pr = (r.get('data') or {}).get('protein_reference') or {}
        pid, doi = pr.get('protein_id'), _norm_doi(r.get('doi_normalized'))
        if pid is None or not doi:
            continue
        for m in a.get('measurements') or []:
            v = m.get('value')
            if isinstance(v, (int, float)):
                key = (float(t), str(m.get('metric_type')), str(m.get('unit')))
                series[pid][doi].setdefault(key, []).append(float(v))
    for pid, dois in series.items():
        for doi, cells in dois.items():
            pts = {k[0]: (sum(vs) / len(vs), k[1], k[2]) for k, vs in cells.items()}
            by_mu = defaultdict(list)
            for t, (v, mt, u) in pts.items():
                by_mu[(mt, u)].append(t)
            best_mu = max(by_mu, key=lambda k: len(by_mu[k]))
            ts = sorted(by_mu[best_mu])
            tv = {t: pts[t][0] for t in ts}
            if len(ts) >= 3:
                optima.append({'protein_id': pid, 'doi': doi,
                               't_star': float(max(ts, key=lambda t: tv[t]))})
            if len(ts) >= 2:
                for i, ta in enumerate(ts):
                    for tb in ts[i + 1:]:
                        if tv[ta] != tv[tb]:
                            hi, lo = (ta, tb) if tv[ta] > tv[tb] else (tb, ta)
                            prefs.append({'protein_id': pid, 'doi': doi,
                                          't_hi': float(hi), 't_lo': float(lo)})
    _PAZY_CACHE = (optima, prefs)
    return _PAZY_CACHE


def _pazy_filter(items, rows):
    """Keep only PAZy items whose DOI belongs to a row of the current partition."""
    allowed = {_norm_doi(r.get('doi')) for r in rows}
    allowed.discard('')
    return [o for o in items if o['doi'] in allowed]


def _pazy_pair_records(prefs, rows):
    """Synthetic pair records: PAZy preferences attached to same-paper rows."""
    out = []
    for p in prefs:
        for r in rows:
            if _norm_doi(r.get('doi')) == p['doi']:
                q = dict(r)
                q['temperature_1'], q['temperature_2'], q['preferred'] = \
                    p['t_hi'], p['t_lo'], 1
                q['experiment_id'] = f"pazy_series_{p['protein_id']}"
                out.append(q)
    return out


def _pazy_pseudo_aug(optima, rows, X, y, w):
    """Pseudo-optimum label rows: PAZy series peaks attached to same-paper rows."""
    by_doi = defaultdict(list)
    for i, r in enumerate(rows):
        by_doi[_norm_doi(r.get('doi'))].append(i)
    Xp, yp, wp = [], [], []
    for o in optima:
        for i in by_doi.get(o['doi'], []):
            Xp.append(X[i])
            yp.append(o['t_star'])
            wp.append(PAZY_PSEUDO_WEIGHT * float(w[i]))
    if not Xp:
        return X, y, w
    return (np.vstack([X, np.array(Xp)]),
            np.concatenate([y, np.array(yp, float)]),
            np.concatenate([w, np.array(wp, float)]))


def _fit_ordinal_pazy(ctx, X, y, w, leaves=12, wt=None):
    """_fit_ordinal + PAZy series supervision (pairs and/or pseudo-optima)."""
    prefs = ctx.get('pazy_prefs') or []
    optima = ctx.get('pazy_optima') or []
    pairs_ext = list(ctx['pairs'])
    if PAZY_USE_PAIRS and prefs:
        pairs_ext += _pazy_pair_records(prefs, ctx['rows'])
    X2, y2, w2 = X, y, w
    if PAZY_USE_PSEUDO and optima:
        X2, y2, w2 = _pazy_pseudo_aug(optima, ctx['rows'], X, y, w)
    sub = dict(ctx, pairs=pairs_ext)
    return _fit_ordinal(sub, X2, y2, w2, leaves=leaves, wt=wt)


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
        return _fit_ordinal_pazy(ctx, ctx['X'], y, w, leaves=12)
    if kind == 'ordinal_deep':
        return _fit_ordinal_pazy(ctx, ctx['X'], y, w, leaves=24)
    if kind == 'know_ord_tail':
        aug = know_frame(ctx['frame'])
        enc2 = Encoder(aug).fit(aug)
        sub = dict(ctx, enc=enc2, columns=list(aug.columns), X=enc2.transform(aug))
        model = _fit_ordinal_pazy(sub, sub['X'], y, weights_tail(y), leaves=12)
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
    pazy_opt, pazy_prefs = _pazy_series()
    pazy_opt = _pazy_filter(pazy_opt, rows)          # outer-train scope
    pazy_prefs = _pazy_filter(pazy_prefs, rows)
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
    for tr, va in GroupKFold(n_splits=min(3, len(set(groups)))).split(y, groups=groups):
        train_rows = [rows[i] for i in tr]
        valid_rows = [rows[i] for i in va]
        held = set(groups[va])
        train_pairs = [r for r in pairs if r['paper_id'] not in held]
        ctx = {'X': X_all[tr], 'columns': list(frame.columns), 'enc': enc,
               'pairs': train_pairs, 'frame': frame.iloc[tr].reset_index(drop=True),
               'rows': train_rows,
               'pazy_optima': _pazy_filter(pazy_opt, train_rows),
               'pazy_prefs': _pazy_filter(pazy_prefs, train_rows)}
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
            'frame': frame, 'rows': rows,
            'pazy_optima': pazy_opt, 'pazy_prefs': pazy_prefs}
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
