"""Release integrity and isolation of unlabelled supplementary evidence."""
import hashlib
import json
from pathlib import Path

from benchmark.dataset import load_dataset, read_jsonl
from benchmark.splits import iter_folds, load_splits, partition, check_no_leakage

ROOT = Path(__file__).resolve().parents[1]


def test_release_checksums_and_frozen_releases():
    for version in ['v1.0', 'v1.0.1', 'v1.0.1-prepazy']:
        base = ROOT / 'data' / 'dataset' / version
        meta = json.loads((base / 'metadata.json').read_text())
        for name, info in meta['files'].items():
            assert hashlib.sha256((base / name).read_bytes()).hexdigest() == info['sha256']


def test_v1_0_1_is_prepazy_plus_pazy_series_labels():
    old, new = load_dataset('v1.0.1-prepazy'), load_dataset('v1.0.1')
    # the scored pre-PAZy optimum set survives content-identical, in order
    assert [r.raw for r in old.optimal] == [r.raw for r in new.optimal[:len(old.optimal)]]
    original = {r.id: r.raw for r in old.pairs}
    added_opt = new.optimal[len(old.optimal):]
    added_pairs = new.pairs[len(old.pairs):]
    assert len(added_opt) == 4 and len(added_pairs) == 26
    assert all(r.raw == original[r.id] for r in new.pairs[:len(old.pairs)])
    # every added record is PAZY-series-derived and paper-scoped
    assert all(r.raw['label_source'] == 'C_pazy_series' for r in added_opt)
    assert all(r.raw['experiment_id'].startswith('pazy_series_')
               for r in added_opt + added_pairs)
    assert all(r.raw['enzyme_id'] is None and r.raw['organism'] is None
               for r in added_opt + added_pairs)
    assert all(r.raw['best_temperature'] in r.raw['tested_temperatures'] for r in added_opt)


def test_v1_0_1_supplement_and_union_partition():
    new = load_dataset('v1.0.1')
    base = ROOT / 'data/dataset/v1.0.1'
    supplement = list(read_jsonl(base / 'pazy_assays.jsonl'))
    union = list(read_jsonl(base / 'combined.jsonl'))
    assert len(supplement) == 1489
    assert len(union) == len(new.optimal) + len(new.pairs) + len(supplement)
    assert {r['id'] for r in supplement}.isdisjoint(r.id for r in new.optimal + new.pairs)
    # no retained PAZY assay shares a (doi, polymer family) group with an
    # OpenPlastic record; the C_pazy_series records are PAZY-derived, not OpenPlastic
    op_groups = {(r['doi_normalized'], r['polymer_family_for_review']) for r in union
                 if r['record_type'] in ('openplastic_optimum', 'openplastic_comparison')}
    assert all((r['doi_normalized'], r['polymer_family_for_review']) not in op_groups
               for r in supplement)
    # every derived label carries provenance back to its source series
    for r in union:
        if r['record_type'].startswith('pazy_series_'):
            assert r['provenance']['extraction']['protein_id'] is not None
    for _, _, test_papers in iter_folds(load_splits('v1.0.1')):
        tr, te = partition(new.optimal, test_papers)
        pr, _ = partition(new.pairs, test_papers)
        check_no_leakage(tr, pr, te)
