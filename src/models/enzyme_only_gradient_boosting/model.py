"""Enzyme-only scalar regression; all fitted state is training-fold local."""
from collections import Counter
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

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
    """Fit only provided optimal labels; comparisons are not treated as optima."""
    rows = [r for r in optimal_data if r.get(TARGET) is not None
            and np.isfinite(float(r[TARGET]))]
    y = np.array([float(r[TARGET]) for r in rows])
    raw = np.array([sequence_features(r) for r in rows]).reshape(-1, 42)
    columns = np.flatnonzero(np.any(np.isfinite(raw), axis=0))
    model = {"columns": columns, "regressor": None,
             "fallback": float(y.mean()) if len(y) else DEFAULT}
    if len(rows) < 2 or not len(columns):
        return model
    model["medians"] = np.nanmedian(raw[:, columns], axis=0)
    model["scaler"] = StandardScaler()
    x = model["scaler"].fit_transform(encode(model, raw))
    model["target_mean"] = float(y.mean())
    model["target_scale"] = float(y.std()) or 1.0
    if ARCHITECTURE == "ridge":
        regressor = Ridge(alpha=10.0, solver="svd")
    elif ARCHITECTURE == "gradient_boosting":
        regressor = GradientBoostingRegressor(
            n_estimators=200, learning_rate=0.03, max_depth=2,
            min_samples_leaf=8, loss="squared_error", random_state=SEED)
    elif ARCHITECTURE == "mlp":
        regressor = MLPRegressor(
            hidden_layer_sizes=(32, 16), activation="relu", solver="adam",
            alpha=1.0, batch_size=min(64, len(rows)), learning_rate_init=0.001,
            max_iter=1000, tol=1e-4, n_iter_no_change=30,
            early_stopping=False, random_state=SEED)
    else:
        raise ValueError(ARCHITECTURE)
    # Single-thread numerical libraries avoid oversubscription during evaluation.
    with threadpool_limits(limits=1):
        regressor.fit(x, (y - model["target_mean"]) / model["target_scale"])
    model["regressor"] = regressor
    return model


def predict(model, sample):
    raw = sequence_features(sample)
    available = len(model["columns"]) and np.any(np.isfinite(raw[model["columns"]]))
    value = model["fallback"]
    if model["regressor"] is not None and available:
        x = model["scaler"].transform(encode(model, raw))
        value = (float(model["regressor"].predict(x)[0]) * model["target_scale"]
                 + model["target_mean"])
    if TASK == "ph":
        return float(np.clip(value, 0.0, 14.0))
    # Common, fixed decoder for the three scalar-regression architectures.
    # Rank grid points by distance to the prediction; lower temperature breaks ties.
    return sorted(GRID, key=lambda t: (abs(t - value), t))[:3]

TASK = 'temperature'
TARGET = 'best_temperature'
ARCHITECTURE = 'gradient_boosting'
DEFAULT = 50.0
GRID = [20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0]
