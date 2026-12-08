"""Independent biodegradation task: strict inputs and endpoint-aware scoring.

One model is trained per fold with every endpoint identity preserved in the training
records. The endpoint is a task selector, not a prediction-time feature: ``predict`` is
asked for the endpoint of the held-out record separately, exactly as the earlier
separate per-endpoint models were selected by the evaluator. Raw percentage labels are
never pooled across endpoints; the headline Degradation Index is a weighted mean of the
three endpoint scores (100 - MAE).
"""
from pathlib import Path
import hashlib
import json
import math
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
INPUT_FIELDS = ('enzyme_sequence', 'polymer', 'polymer_class', 'sequence_embedding')
DEFAULT_WEIGHTS = {
    'mass_loss_percent': 0.45,
    'depolymerization_percent': 0.45,
    'conversion_percent': 0.10,
}


def load_config():
    return yaml.safe_load((ROOT / 'configs/biodegradation_config.yaml').read_text())


def load_records():
    path = ROOT / 'data/dataset/biodegradation' / load_config()['dataset_version'] / 'measurements.jsonl'
    return [json.loads(line) for line in path.open()]


def endpoint_weights(config=None):
    config = config or load_config()
    weights = dict((config.get('score') or {}).get('weights') or DEFAULT_WEIGHTS)
    endpoints = list(config['task']['endpoints'])
    if set(weights) != set(endpoints):
        raise ValueError(f'endpoint weights {sorted(weights)} do not match {endpoints}')
    if not math.isclose(sum(weights.values()), 1.0, abs_tol=1e-12):
        raise ValueError('endpoint weights must sum to 1')
    return weights


def weighted_index(endpoint_scores, weights=None):
    weights = dict(weights or endpoint_weights())
    missing = sorted(set(weights) - set(endpoint_scores))
    if missing:
        raise ValueError(f'missing endpoint scores for the Degradation Index: {missing}')
    return float(sum(float(weights[endpoint]) * float(endpoint_scores[endpoint])
                     for endpoint in weights))


def prediction_view(row):
    # No arbitrary features dict, provenance, source, paper, endpoint, or conditions.
    return {k: row[k] for k in INPUT_FIELDS}


def training_view(rows):
    # Endpoint identity is preserved for training-time routing / multi-task fitting.
    return [dict(prediction_view(r), degradation_percent=r['degradation_percent'],
                 endpoint=r['endpoint'], paper_id=r['paper_id']) for r in rows]


def metrics(y, prediction, papers):
    y, p = np.asarray(y, dtype=float), np.asarray(prediction, dtype=float)
    if not len(y) or not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError('Expected nonempty finite labels and predictions')
    error = np.abs(y-p)
    mae = float(error.mean())
    variance = float(np.sum((y-y.mean())**2))
    per_paper = [float(error[np.asarray(papers)==paper].mean()) for paper in sorted(set(papers))]
    return {'mae': mae, 'rmse': float(np.sqrt(np.mean((y-p)**2))),
            'r2': float(1-np.sum((y-p)**2)/variance) if variance > 0 else None,
            'score': 100.0-mae, 'paper_macro_mae': float(np.mean(per_paper)),
            'n_records': len(y), 'n_papers': len(set(papers))}


def validate_prediction(value):
    if isinstance(value, bool) or not isinstance(value, (int,float,np.number)):
        raise ValueError('Expected one scalar percentage')
    value = float(value)
    if not math.isfinite(value) or not 0 <= value <= 100:
        raise ValueError('Prediction must be finite and in [0,100]')
    return value


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
