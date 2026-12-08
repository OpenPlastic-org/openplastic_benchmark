"""Validate the endpoint-aware degradation interface on synthetic records only."""
from pathlib import Path
import argparse
import sys
import random
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmark.validation import validate_structure, validate_metadata, load_model_module
from benchmark.biodegradation import prediction_view, training_view, validate_prediction

ENDPOINTS = ('mass_loss_percent', 'depolymerization_percent', 'conversion_percent')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    args = ap.parse_args()
    path = Path(args.model).resolve()
    validate_structure(path)
    meta = validate_metadata(path)
    # The shared lookup adapter is task-agnostic in metadata; every other submission
    # declares the degradation task explicitly.
    assert meta.get('task') in (None, 'biodegradation_percentage')
    rng = random.Random(2026)
    rows = []
    for i in range(36):
        rows.append({
            'enzyme_sequence': ''.join(rng.choices('ACDEFGHIKLMNPQRSTVWY', k=80)),
            'sequence_embedding': [rng.random() if i % 2 else None for _ in range(16)],
            'polymer': ['PET', 'PCL', 'PLA'][i % 3],
            'polymer_class': 'polyester',
            'paper_id': 'synthetic_' + str(i % 6),
            'endpoint': ENDPOINTS[i % len(ENDPOINTS)],
            'degradation_percent': rng.uniform(0, 100),
        })
    module = load_model_module(path)
    # One call with every endpoint: endpoint identity must be preserved for training.
    model = module.train(training_view(rows), [])
    for row in rows[:12]:
        pred = validate_prediction(
            module.predict(model, prediction_view(row), row['endpoint']))
        assert 0.0 <= pred <= 100.0
    print(f"Validated endpoint-aware interface for {path.name}")
