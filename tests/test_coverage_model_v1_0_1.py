"""Scoring semantics for the coverage model on dataset v1.0.1."""
import importlib.util
from pathlib import Path
import numpy as np

from benchmark.metrics import compute_all
from benchmark.scoring import load_config, openplastic_score

spec = importlib.util.spec_from_file_location('coverage_model_v1_0_1', Path(__file__).resolve().parents[1] / 'submissions/openplastic_coverage_ensemble_v1_0_1/model.py')
model = importlib.util.module_from_spec(spec)
spec.loader.exec_module(model)


def test_boundary_labels_cover_both_neighbours():
    masks = model.outcome([4.4, 15., 25., 30., 35., 85., 90.])
    assert masks.tolist() == [0, 1, 3, 2, 6, 192, 128]


def test_greedy_coverage_avoids_spending_two_guesses_on_same_outcome():
    p = np.zeros((1, len(model.MASKS)))
    p[0, np.flatnonzero(model.MASKS == 3)[0]] = .8  # 25 C: 20 or 30 hits
    p[0, np.flatnonzero(model.MASKS == 128)[0]] = .2
    pred = model.recommendations(p)[0]
    assert pred[:2].tolist() == [20., 90.]
    assert len(set(pred)) == 3


def test_inner_utility_matches_official_micro_macro_score():
    y = np.array([20., 30., 40., 50., 55., 60., 65., 70., 80., 90.])
    p = np.random.default_rng(51).dirichlet(np.ones(len(model.MASKS)), len(y))
    cfg = load_config()
    metrics = compute_all(y, model.recommendations(p), 5., 10., cfg['macro_groups'])
    expected = openplastic_score(metrics, cfg['score']['weights'])
    assert abs(100 * model.utility(y, p) - expected) < 1e-4


def test_feature_extraction_ignores_outcomes_and_source_identifiers():
    clean = {'features': {'ph': 7.}, 'enzyme_sequence': 'AKDE', 'polymer': 'PET'}
    injected = dict(clean, best_temperature=80, temperature_1=20, preferred=1,
                    paper_id='paper_secret', doi='secret', label_source='A_reported',
                    experiment_id='secret', tested_temperatures=[80], paper_year=2026)
    assert model.features(clean) == model.features(injected)


def test_thermal_class_uses_biology_not_labels():
    thermo = {'features': {'genus': 'Thermobifida', 'phylum': None}, 'organism': 'Thermobifida fusca'}
    hyper = {'features': {'genus': 'Pyrococcus', 'phylum': None}, 'organism': 'Pyrococcus furiosus'}
    psychro = {'features': {'genus': None, 'phylum': None}, 'organism': 'Psychrobacter sp.'}
    meso = {'features': {'genus': 'Fusarium', 'phylum': 'Ascomycota'}, 'organism': 'Fusarium solani'}
    epithet = {'features': {'genus': 'Bacillus', 'phylum': 'Bacillota'},
               'organism': 'Geobacillus stearothermophilus'}
    assert model.thermal_class(thermo) == 1.0
    assert model.thermal_class(hyper) == 2.0
    assert model.thermal_class(psychro) == -1.0
    assert model.thermal_class(meso) == 0.0
    assert model.thermal_class(epithet) == 1.0
    # outcome/identifier fields must not influence the class
    injected = dict(thermo, best_temperature=20, paper_id='x', doi='y')
    assert model.thermal_class(injected) == 1.0
