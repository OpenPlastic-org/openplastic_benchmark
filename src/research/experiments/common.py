"""Leakage-free inner-CV harness for family comparison.

For each of the 15 official outer folds (frozen splits, v1.0.1) this harness takes
ONLY the training partition -- exactly what a submission's train() receives -- and
runs paper-grouped inner cross-validation inside it. Variants are compared by the
official utility (identical semantics to the benchmark score; equality is asserted
by tests/test_coverage_model.py). Outer test labels are never read.

Usage:
    python src/research/experiments/run.py --kinds base,knn,pazy --workers 3
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from benchmark.dataset import load_dataset, load_embeddings
from benchmark.metrics import compute_all
from benchmark.scoring import load_config, openplastic_score
from benchmark.splits import iter_folds, load_splits, partition

_spec = importlib.util.spec_from_file_location(
    "coverage_model", ROOT / "src/models/openplastic_coverage_ensemble/model.py")
CM = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(CM)

CONFIG = load_config()
DATASET_VERSION = "v1.0.1"

# --------------------------------------------------------------------------- data

_DATA = None
_SPLITS = None
_PAZY = None


def data():
    global _DATA, _SPLITS
    if _DATA is None:
        _DATA = load_dataset(DATASET_VERSION, ROOT)
        _SPLITS = load_splits(DATASET_VERSION, CONFIG["evaluation"]["split"], ROOT)
    return _DATA, _SPLITS


def norm_doi(s):
    return (s or "").strip().lower()


def load_pazy():
    """PAZy supplementary assays reduced to (doi, T, activity, family, ph, hours)."""
    global _PAZY
    if _PAZY is None:
        recs = [json.loads(l) for l in open(ROOT / "data/dataset/v1.0.1/pazy_assays.jsonl")]
        out = []
        for p in recs:
            d = p.get("data", {})
            a = d.get("assay", {})
            cond = a.get("conditions") or {}
            t = cond.get("temperature_c")
            if t is None:
                continue
            ms = a.get("measurements") or d.get("measurements") or []
            acts = [m.get("value") for m in ms if isinstance(m.get("value"), (int, float))]
            out.append({
                "doi": norm_doi(p.get("doi_normalized")),
                "T": float(t),
                "activity": max(acts) if acts else None,
                "family": p.get("polymer_family_for_review"),
                "ph": cond.get("ph"),
                "hours": cond.get("duration_value"),
            })
        _PAZY = out
    return _PAZY


# --------------------------------------------------------------- cached featurisation

_ENC_CACHE: dict[str, dict] = {}


def cached_features(row):
    key = row.get("id") or repr(sorted(row.items()))[:80]
    f = _ENC_CACHE.get(key)
    if f is None:
        f = CM.features(row)
        _ENC_CACHE[key] = f
    return f


def featurise(rows):
    return [cached_features(r) for r in rows]


def dense_frame(feats):
    """One dense design frame, same treatment for every kind."""
    import pandas as pd
    names = sorted({k for f in feats for k in f})
    cats = [k for k in names if any(isinstance(f.get(k), str) for f in feats)]
    data = {}
    for k in names:
        if k in cats:
            data[k] = [str(f[k]) if f.get(k) is not None else "__missing__" for f in feats]
        else:
            data[k] = [float(f[k]) if isinstance(f.get(k), (float, int)) else np.nan
                       for f in feats]
    return pd.DataFrame(data, columns=names)


class Encoder:
    """Fit-once dense encoder: one-hot categories, median-imputed numerics + indicators.

    Fitted on a fold's training rows; category *identity* and imputation medians are
    unsupervised feature statistics, so no outcome information is involved.
    """

    def __init__(self, frame):
        from sklearn.compose import ColumnTransformer
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import OneHotEncoder
        self.columns = list(frame.columns)
        self.cats = [c for c in self.columns if frame[c].dtype == object]
        self.ct = ColumnTransformer(
            [("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), self.cats),
             ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True,
                                                  keep_empty_features=True)),
              [c for c in self.columns if c not in self.cats])],
            verbose_feature_names_out=False)

    def _prepare(self, frame):
        """Coerce to fitted dtypes: categoricals to strings, numerics to float."""
        import pandas as pd
        frame = frame.reindex(columns=self.columns)
        fixed = {}
        for c in self.columns:
            col = frame[c]
            if c in self.cats:
                fixed[c] = [("__missing__" if v is None or (isinstance(v, float) and v != v)
                             else (v if isinstance(v, str) else str(v)))
                            for v in col]
            else:
                fixed[c] = pd.to_numeric(col, errors="coerce")
        return pd.DataFrame(fixed, columns=self.columns)

    def fit(self, frame):
        self.ct.fit(self._prepare(frame))
        return self

    def transform(self, frame):
        return np.asarray(self.ct.transform(self._prepare(frame)), dtype=float)


# ------------------------------------------------------------------- inner CV core

def inner_folds(groups, n_splits=3):
    from sklearn.model_selection import GroupKFold
    if len(set(groups)) < n_splits:
        return [(np.arange(len(groups)), np.arange(len(groups)))]
    return list(GroupKFold(n_splits=n_splits).split(np.zeros(len(groups)), groups=groups))


def official_metrics(y, preds):
    """Full official metric block for one pooled prediction set."""
    ev = CONFIG["evaluation"]
    m = compute_all(y, preds, ev["tolerance_c"], ev["secondary_tolerance_c"],
                    CONFIG["macro_groups"])
    m["openplastic_score"] = openplastic_score(m, CONFIG["score"]["weights"],
                                               CONFIG["score"]["scale"])
    return m


def run_variant(outer_folds, kind, spec, verbose=False):
    """Run one variant across the given outer folds; returns per-fold inner utilities.

    spec is a dict with:
      make_ctx(train_rows, train_pairs) -> ctx        (PAZy slices etc., train papers only)
      fit(ctx, rows, feats, X, y, g, w) -> model
      dist(model, rows, feats, X) -> (n, len(CM.MASKS)) probabilities
    Outer test rows are never touched; every fit sees inner-train data only.
    """
    utils, metrics = [], []
    for rep, fold, test_papers in outer_folds:
        d, _ = data()
        train_opt, _ = partition(d.optimal, test_papers)          # test rows never used
        train_pair, _ = partition(d.pairs, test_papers)
        rows = [r.raw for r in train_opt if r.get("best_temperature") is not None]
        pairs = [r.raw for r in train_pair]
        y = np.array([r["best_temperature"] for r in rows], float)
        g = np.array([r["paper_id"] for r in rows])
        w = CM.weights(y)
        feats = featurise(rows)
        frame = dense_frame(feats)
        enc = Encoder(frame).fit(frame)
        X_all = enc.transform(frame)
        pooled_p = np.zeros((len(rows), len(CM.MASKS)))
        for tr, va in inner_folds(g):
            held = set(g[va])
            tr_rows = [rows[i] for i in tr]
            tr_pairs = [p for p in pairs if p["paper_id"] not in held]
            ctx = spec["make_ctx"](tr_rows, tr_pairs)
            ctx["enc"] = enc
            model = spec["fit"](ctx, tr_rows, [feats[i] for i in tr], X_all[tr],
                                y[tr], g[tr], w[tr])
            pooled_p[va] = spec["dist"](model, [rows[i] for i in va],
                                        [feats[i] for i in va], X_all[va])
        post = spec.get("post")
        if post is not None:
            pooled_p = post(pooled_p)
        u = CM.utility(y, pooled_p)
        m = official_metrics(y, CM.recommendations(pooled_p))
        utils.append(u)
        metrics.append(m)
        if verbose:
            print(f"    [{kind}] rep {rep} fold {fold}: inner utility {100*u:.2f}", flush=True)
    return np.array(utils), metrics


def outer_folds_all():
    _, splits = data()
    return list(iter_folds(splits))
