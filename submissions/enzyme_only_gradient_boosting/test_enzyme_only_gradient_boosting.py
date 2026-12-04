"""Synthetic checks of the sequence-only boundary and deterministic fallback."""
import importlib.util
from pathlib import Path
import numpy as np

spec = importlib.util.spec_from_file_location("sequence_submission", Path(__file__).with_name("model.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def records():
    return [{"enzyme_sequence": "ACDEFGHIK" * (i + 1),
             "features": {"esm_pc0": float(i), "tm_self": 20 + i},
             "paper_id": f"p{i % 3}", "polymer": "PET",
             m.TARGET: float(30 + i * 5) if m.TASK == "temperature" else 5.0 + i / 2}
            for i in range(10)]


def test_nonsequence_fields_cannot_change_training_or_prediction():
    rows = records()
    changed = [dict(r, polymer="OTHER", organism="OTHER", enzyme_id="OTHER",
                    features=dict(r["features"], tm_self=999, ph=14,
                                  crystallinity=100, polymer="OTHER")) for r in rows]
    a, b = m.train(rows, []), m.train(changed, [{"garbage": "ignored"}])
    for original, modified in zip(rows, changed):
        np.testing.assert_equal(m.sequence_features(original), m.sequence_features(modified))
        assert m.predict(a, original) == m.predict(a, modified) == m.predict(b, modified)


def test_empty_missing_and_unseen_inputs_are_valid():
    for rows in [[], [{m.TARGET: 7.0 if m.TASK == "ph" else 55.0}], records()]:
        model = m.train(rows, [])
        for sample in [{}, {"enzyme_sequence": "XXX"},
                       {"enzyme_sequence": "WWWW", "features": {"esm_pc0": float("inf")}}]:
            pred = m.predict(model, sample)
            if m.TASK == "ph":
                assert np.isfinite(pred) and 0 <= pred <= 14
            else:
                assert len(pred) == len(set(pred)) == 3
                assert set(pred) <= set(m.GRID)


def test_imputation_uses_only_training_values():
    rows = records()
    rows[0]["features"]["esm_pc0"] = None
    model = m.train(rows, [])
    j = list(model["columns"]).index(21)
    assert model["medians"][j] == np.median(np.arange(1, 10))
    assert 22 not in model["columns"]  # absent embedding column is dropped


def test_requested_architecture_and_determinism():
    from sklearn.linear_model import Ridge
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.neural_network import MLPRegressor
    expected = {"ridge": Ridge, "gradient_boosting": GradientBoostingRegressor,
                "mlp": MLPRegressor}[m.ARCHITECTURE]
    a, b = m.train(records(), []), m.train(records(), [])
    assert isinstance(a["regressor"], expected)
    for sample in records():
        assert m.predict(a, sample) == m.predict(b, sample)
