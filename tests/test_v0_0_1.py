"""Release integrity for dataset v0.0.1 (PAZy-expanded, condition-aware v2 standard)."""
import json
from pathlib import Path

from benchmark.dataset import load_dataset, read_jsonl
from benchmark.splits import iter_folds, load_splits, partition, check_no_leakage

ROOT = Path(__file__).resolve().parents[1]


def test_v0_0_1_release_checksums():
    base = ROOT / 'data/dataset/v0.0.1'
    meta = json.loads((base / 'metadata.json').read_text())
    assert meta['dataset_version'] == 'v0.0.1'
    for name, info in meta['files'].items():
        import hashlib
        assert hashlib.sha256((base / name).read_bytes()).hexdigest() == info['sha256']


def test_v0_0_1_is_prepazy_plus_v2_pazy_series_labels():
    old, new = load_dataset('v1.0.1-prepazy'), load_dataset('v0.0.1')
    # the inherited corpus survives content-identical, in order
    assert [r.raw for r in old.optimal] == [r.raw for r in new.optimal[:len(old.optimal)]]
    original = {r.id: r.raw for r in old.pairs}
    assert all(r.raw == original[r.id] for r in new.pairs[:len(old.pairs)])
    added_opt = new.optimal[len(old.optimal):]
    added_pairs = new.pairs[len(old.pairs):]
    assert len(added_opt) == 26 and len(added_pairs) == 385
    # every added record is PAZY-series-derived under the v2 experiment namespace,
    # paper-scoped, sequence-less, and its optimum lies inside its tested series
    assert all(r.raw['label_source'] == 'C_pazy_series' for r in added_opt)
    assert all(r.raw['experiment_id'].startswith('pazy_exp_')
               for r in added_opt + added_pairs)
    assert all(r.raw['enzyme_id'] is None and r.raw['organism'] is None
               for r in added_opt + added_pairs)
    assert all(r.raw['best_temperature'] in r.raw['tested_temperatures']
               and len(r.raw['tested_temperatures']) >= 3 for r in added_opt)
    assert all(r.raw['temperature_1'] != r.raw['temperature_2'] for r in added_pairs)
    # per-experiment normalization, as for every comparison in the benchmark
    assert all(0 < r.raw['comparison_weight'] <= 1 for r in added_pairs)


def test_v0_0_1_new_papers_have_distinct_identities():
    new = load_dataset('v0.0.1')
    old_dois = set()
    for version in ('v1.0', 'v1.0.1-prepazy'):
        for r in read_jsonl(ROOT / f'data/dataset/{version}/optimal_temperature.jsonl'):
            if r.get('doi'):
                old_dois.add(r['doi'].strip().lower())
        for r in read_jsonl(ROOT / f'data/dataset/{version}/temperature_pairs.jsonl'):
            if r.get('doi'):
                old_dois.add(r['doi'].strip().lower())
    meta = json.loads((ROOT / 'data/dataset/v0.0.1/metadata.json').read_text())
    new_paper_dois = set(meta['new_paper_map'])
    # a new paper id never shares a DOI with an inherited paper (no split identities)
    assert new_paper_dois.isdisjoint(old_dois)
    pazy_rows = [r for r in new.optimal + new.pairs
                 if r.paper_id.startswith('paper_pazy')]
    assert pazy_rows, 'expected labels on new PAZY-only papers'
    assert all(r.get('paper_year') is None for r in pazy_rows)
    assert all(r.get('doi') in new_paper_dois for r in pazy_rows)


def test_v0_0_1_supplement_and_union_partition():
    base = ROOT / 'data/dataset/v0.0.1'
    new = load_dataset('v0.0.1')
    supplement = list(read_jsonl(base / 'pazy_assays.jsonl'))
    union = list(read_jsonl(base / 'combined.jsonl'))
    assert len(supplement) == 1489
    assert len(union) == len(new.optimal) + len(new.pairs) + len(supplement)
    assert {r['id'] for r in supplement}.isdisjoint(r.id for r in new.optimal + new.pairs)
    # every derived label carries full v2 provenance back to its source experiment
    for r in union:
        if r['record_type'].startswith('pazy_series_'):
            ex = r['provenance']['extraction']
            assert ex['protein_id'] is not None and ex['doi_normalized']
            assert ex['primary_readout']['metric_type']
    # single assay temperatures were never promoted: every provenance chain that
    # produced an optimum shows a >= 3-temperature series
    for r in union:
        if r['record_type'] == 'pazy_series_optimum':
            assert len(r['provenance']['extraction']['experiment_temperatures']) >= 3


def test_v0_0_1_splits_are_paper_disjoint():
    new = load_dataset('v0.0.1')
    splits = load_splits('v0.0.1')
    assert splits['n_papers'] == 394
    for _, _, test_papers in iter_folds(splits):
        tr, te = partition(new.optimal, test_papers)
        pr, _ = partition(new.pairs, test_papers)
        check_no_leakage(tr, pr, te)
