"""LightGBM sequence-polymer ensemble (degradation).

The degradation counterpart of the pH/temperature SeqPoly-Duo models. The evaluator
calls ``train`` once per fold with all three endpoints; the model preserves endpoint
identity and fits one endpoint-specific ensemble, so mass loss, depolymerization and
conversion never share labels.

Each endpoint's ensemble uses the degradation input schema only:
  * raw-sequence composition and dipeptide frequencies;
  * the 16 shipped ESM-2 sequence components (missing stays NaN);
  * polymer and polymer-class one-hot indicators;
  * a smoothed leave-one-out per-polymer target encoding fitted on that endpoint's
    training rows.

The LightGBM shape is selected on a paper-level holdout *inside the training fold* and
the final model averages three seeds. ``predict`` is routed by the endpoint requested by
the evaluator; the endpoint is never a feature.
"""
from __future__ import annotations

from collections import Counter
from statistics import median
from typing import Any

import numpy as np
from sklearn.preprocessing import OneHotEncoder

SEED = 0
AA = "ACDEFGHIKLMNPQRSTVWY"
TE_SHRINK = 5.0
INNER_FRACTION = 0.25
MIN_SELECT_ROWS = 120
N_FINAL_SEEDS = 3

CONFIGS = [
    dict(num_leaves=15, n_estimators=250, learning_rate=0.03,
         min_child_samples=10),
    dict(num_leaves=31, n_estimators=350, learning_rate=0.04,
         min_child_samples=15),
    dict(num_leaves=63, n_estimators=450, learning_rate=0.04,
         min_child_samples=20),
]
DEFAULT_CONFIG = CONFIGS[0]


def _sequence_vector(sequence: Any) -> np.ndarray:
    seq = "".join(a for a in str(sequence or "").upper() if a in AA)
    counts = Counter(seq)
    n = len(seq)
    composition = [np.log1p(n)] + [counts[a] / max(n, 1) for a in AA]
    dipeptide = np.zeros(64)
    for a, b in zip(seq, seq[1:]):
        dipeptide[(AA.index(a) * 20 + AA.index(b)) % 64] += 1
    if n > 1:
        dipeptide /= n - 1
    return np.array(composition + dipeptide.tolist(), dtype=float)


def _numeric(rows: list[dict[str, Any]]) -> np.ndarray:
    out = []
    for row in rows:
        embedding = row.get("sequence_embedding") or []
        emb = [float(v) if v is not None else np.nan for v in embedding[:16]]
        emb += [np.nan] * (16 - len(emb))
        out.append(np.concatenate([_sequence_vector(row.get("enzyme_sequence")), emb]))
    return np.asarray(out, dtype=float)


def _categories(rows: list[dict[str, Any]]) -> np.ndarray:
    return np.asarray([[str(r.get("polymer") or ""),
                        str(r.get("polymer_class") or "")] for r in rows],
                      dtype=object)


class _TargetEncoder:
    """Smoothed per-polymer mean; leave-one-out on the rows used to fit it."""

    def __init__(self, rows: list[dict[str, Any]]):
        self.sums: dict[str, float] = {}
        self.counts: dict[str, int] = {}
        labels = []
        for row in rows:
            label = row.get("degradation_percent")
            if label is None:
                continue
            value = float(label)
            labels.append(value)
            key = str(row.get("polymer") or "")
            self.sums[key] = self.sums.get(key, 0.0) + value
            self.counts[key] = self.counts.get(key, 0) + 1
        self.global_mean = float(np.mean(labels)) if labels else 0.0

    def encode(self, row: dict[str, Any], own_label: float | None = None) -> float:
        key = str(row.get("polymer") or "")
        total = self.sums.get(key, 0.0)
        count = self.counts.get(key, 0)
        if own_label is not None and count:
            total -= float(own_label)
            count -= 1
        return ((total + TE_SHRINK * self.global_mean) /
                (count + TE_SHRINK))


def _fit_one_hot(rows: list[dict[str, Any]]) -> OneHotEncoder:
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    encoder.fit(_categories(rows))
    return encoder


def _design(rows: list[dict[str, Any]], one_hot: OneHotEncoder,
            target: _TargetEncoder, leave_one_out: bool) -> np.ndarray:
    te = np.asarray([[target.encode(
        row, row.get("degradation_percent") if leave_one_out else None)]
        for row in rows], dtype=float)
    return np.hstack([_numeric(rows), one_hot.transform(_categories(rows)), te])


def _params(config: dict[str, Any], seed: int) -> dict[str, Any]:
    return dict(objective="l1", subsample=0.8, subsample_freq=1,
                colsample_bytree=0.8, verbose=-1, random_state=seed, **config)


def _paper_split(rows: list[dict[str, Any]]) -> tuple[list, list]:
    papers = sorted({r["paper_id"] for r in rows})
    rng = np.random.default_rng(SEED)
    rng.shuffle(papers)
    n_val = max(1, int(round(len(papers) * INNER_FRACTION)))
    if len(papers) - n_val < 1:
        return rows, []
    val = set(papers[:n_val])
    return ([r for r in rows if r["paper_id"] not in val],
            [r for r in rows if r["paper_id"] in val])


def _fit_endpoint(rows: list[dict[str, Any]]) -> dict[str, Any]:
    import lightgbm as lgb

    labels = np.array([float(r["degradation_percent"]) for r in rows])
    one_hot = _fit_one_hot(rows)
    target = _TargetEncoder(rows)

    proper, validation = _paper_split(rows)
    selectable = (validation and len(rows) >= MIN_SELECT_ROWS
                  and len(proper) >= MIN_SELECT_ROWS)
    selected = dict(DEFAULT_CONFIG)
    inner_folds = []
    candidate_mae = None
    if selectable:
        inner_one_hot = _fit_one_hot(proper)
        inner_target = _TargetEncoder(proper)
        x_proper = _design(proper, inner_one_hot, inner_target,
                           leave_one_out=True)
        y_proper = np.array([float(r["degradation_percent"]) for r in proper])
        x_val = _design(validation, inner_one_hot, inner_target,
                        leave_one_out=False)
        y_val = np.array([float(r["degradation_percent"]) for r in validation])
        scores = {}
        for index, config in enumerate(CONFIGS):
            model = lgb.LGBMRegressor(**_params(config, SEED + index))
            model.fit(x_proper, y_proper)
            scores[index] = float(np.mean(np.abs(model.predict(x_val) - y_val)))
        best = min(scores, key=lambda i: (scores[i], i))
        selected = dict(CONFIGS[best])
        candidate_mae = {str(i): round(v, 6) for i, v in scores.items()}
        inner_folds.append({
            "training_papers": sorted({r["paper_id"] for r in proper}),
            "validation_papers": sorted({r["paper_id"] for r in validation}),
        })

    x_final = _design(rows, one_hot, target, leave_one_out=True)
    models = []
    for seed in range(N_FINAL_SEEDS):
        model = lgb.LGBMRegressor(**_params(selected, SEED + 100 + seed))
        model.fit(x_final, labels)
        models.append(model)

    return {
        "one_hot": one_hot,
        "target": target,
        "models": models,
        "fallback": float(median(labels)),
        "selection": {
            "config": selected,
            "candidate_mae": candidate_mae,
            "inner_folds": inner_folds,
        },
        "selected": [selected],
    }


def train(optimal_data: list[dict[str, Any]],
          pairwise_data: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    by_endpoint: dict[str, list[dict[str, Any]]] = {}
    for row in optimal_data:
        if row.get("degradation_percent") is None:
            continue
        by_endpoint.setdefault(str(row.get("endpoint") or "endpoint"),
                               []).append(row)
    if not by_endpoint:
        raise ValueError("No training labels")

    models = {endpoint: _fit_endpoint(rows)
              for endpoint, rows in sorted(by_endpoint.items())}
    return {
        "task": "degradation",
        "endpoints": sorted(models),
        "models": models,
        "selection": {ep: item["selection"] for ep, item in models.items()},
        "selected": {ep: item["selected"] for ep, item in models.items()},
        "n_train_records": {ep: len(rows) for ep, rows in by_endpoint.items()},
        "n_train_papers": len({r.get("paper_id") for r in optimal_data}),
    }


def predict(model: dict[str, Any], sample: dict[str, Any],
            endpoint: str | None = None) -> float:
    if endpoint is None and len(model.get("models", {})) == 1:
        endpoint = next(iter(model["models"]))
    fitted = model["models"].get(str(endpoint))
    if fitted is None:
        raise ValueError(f"unknown degradation endpoint {endpoint!r}")
    try:
        x = _design([sample], fitted["one_hot"], fitted["target"],
                    leave_one_out=False)
        value = float(np.mean([m.predict(x)[0] for m in fitted["models"]]))
    except Exception:
        value = float(fitted["fallback"])
    return min(100.0, max(0.0, value))
