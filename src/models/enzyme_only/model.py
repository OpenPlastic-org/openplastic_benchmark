"""Sequence-only Extra Trees; all fitted state belongs to the current fold."""
from collections import Counter
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
EMBEDDINGS = tuple(f"esm_pc{i}" for i in range(16)) + tuple(
    f"esm_dpc{i}" for i in range(4)) + ("esm_delta_norm",)
SEED = 2026


def sequence_features(sample):
    """Explicit allowlist: no identities, polymer, assay metadata or measured Tm."""
    seq = sample.get("enzyme_sequence") or ""
    seq = "".join(str(seq).upper().split())
    counts = Counter(a for a in seq if a in AMINO_ACIDS)
    length = sum(counts.values())
    composition = ([np.log1p(length)] + [counts[a] / length for a in AMINO_ACIDS]
                   if length else [np.nan] * 21)
    features = sample.get("features") or {}
    embedding = []
    for key in EMBEDDINGS:
        value = features.get(key)
        embedding.append(float(value) if isinstance(value, (int, float))
                         and not isinstance(value, bool) and np.isfinite(value)
                         else np.nan)
    return np.array(composition + embedding, dtype=float)


def encode(model, raw):
    x = np.atleast_2d(raw)[:, model["columns"]]
    missing = np.isnan(x)
    return np.concatenate([np.where(missing, model["medians"], x),
                           missing.astype(float)], axis=1)


def train(optimal_data, pairwise_data):
    """Pairs are not optima and are deliberately unused. No file/network reads."""
    rows = [r for r in optimal_data if r.get(TARGET) is not None
            and np.isfinite(float(r[TARGET]))]
    y = np.array([float(r[TARGET]) for r in rows])
    raw = np.array([sequence_features(r) for r in rows]).reshape(-1, 42)
    columns = np.flatnonzero(np.any(np.isfinite(raw), axis=0))
    model = {"columns": columns, "forest": None}
    if TASK == "temperature":
        classes, inverse = np.unique(y, return_inverse=True)
        prior = np.bincount(inverse, minlength=len(classes)).astype(float)
        model.update(classes=classes, prior=prior / prior.sum() if len(y) else prior)
        weights = None
    else:
        # Equal total weight per training paper, matching the scoring unit.
        papers = [r.get("paper_id", "unknown") for r in rows]
        counts = Counter(papers)
        weights = np.array([1.0 / counts[p] for p in papers])
        model["fallback"] = float(np.average(y, weights=weights)) if len(y) else 7.0
    if len(rows) < 2 or not len(columns):
        return model
    model["medians"] = np.nanmedian(raw[:, columns], axis=0)
    params = dict(n_estimators=160, min_samples_leaf=3, max_features=0.8,
                  random_state=SEED, n_jobs=1)
    forest = (ExtraTreesClassifier(**params) if TASK == "temperature"
              else ExtraTreesRegressor(**params))
    forest.fit(encode(model, raw), inverse if TASK == "temperature" else y,
               sample_weight=weights)
    model["forest"] = forest
    return model


def predict(model, sample):
    raw = sequence_features(sample)
    available = len(model["columns"]) and np.any(np.isfinite(raw[model["columns"]]))
    forest = model["forest"]
    if TASK == "ph":
        value = (forest.predict(encode(model, raw))[0]
                 if forest is not None and available else model["fallback"])
        return float(np.clip(value, 0.0, 14.0))
    probabilities = (forest.predict_proba(encode(model, raw))[0]
                     if forest is not None and available else model["prior"])
    # Baseline's greedy coverage, now under a sequence-conditional distribution.
    remaining = probabilities.copy()
    chosen = []
    for _ in range(3):
        gains = [float(remaining[np.abs(model["classes"] - t) <= 5.0].sum())
                 if t not in chosen else -1.0 for t in GRID]
        best = GRID[int(np.argmax(gains))]
        chosen.append(best)
        remaining[np.abs(model["classes"] - best) <= 5.0] = 0.0
    return chosen

TASK = 'temperature'
TARGET = 'best_temperature'
GRID = [20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0]
