"""Release integrity and isolation of unlabelled supplementary evidence."""
import hashlib
import json
from pathlib import Path

from benchmark.dataset import load_dataset, read_jsonl
from benchmark.splits import iter_folds, load_splits, partition, check_no_leakage

ROOT = Path(__file__).resolve().parents[1]


def test_release_checksums_and_frozen_v1_0():
    for version in ['v1.0', 'v1.0.1']:
        base = ROOT / 'dataset' / version
        meta = json.loads((base / 'metadata.json').read_text())
        for name, info in meta['files'].items():
            assert hashlib.sha256((base / name).read_bytes()).hexdigest() == info['sha256']


def test_v1_0_1_labels_and_supplement_partition():
    old, new = load_dataset('v1.0'), load_dataset('v1.0.1')
    assert [r.raw for r in old.optimal] == [r.raw for r in new.optimal]
    original = {r.id: r.raw for r in old.pairs}
    assert len(new.pairs) == len(old.pairs) - 9
    assert all(r.raw == original[r.id] for r in new.pairs)
    base = ROOT / 'dataset/v1.0.1'
    supplement = list(read_jsonl(base / 'pazy_assays.jsonl'))
    union = list(read_jsonl(base / 'combined.jsonl'))
    assert len(supplement) == 1489
    assert len(union) == len(new.optimal) + len(new.pairs) + len(supplement)
    assert {r['id'] for r in supplement}.isdisjoint(r.id for r in new.optimal + new.pairs)
    op_groups = {(r['doi_normalized'], r['polymer_family_for_review']) for r in union if r['record_type'] != 'pazy_assay'}
    assert all((r['doi_normalized'], r['polymer_family_for_review']) not in op_groups for r in supplement)
    for _, _, test_papers in iter_folds(load_splits('v1.0.1')):
        tr, te = partition(new.optimal, test_papers)
        pr, _ = partition(new.pairs, test_papers)
        check_no_leakage(tr, pr, te)
