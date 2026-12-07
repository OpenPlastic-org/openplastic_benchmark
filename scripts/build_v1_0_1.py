"""Build v1.0.1 from the audited union; PAZY assays are supplementary, not labels."""
import json
from pathlib import Path
import shutil
from datetime import datetime, timezone

from merge_pazy import sha, write_json, write_lines

ROOT = Path(__file__).resolve().parents[1]


def build():
    candidate = ROOT / 'data/dataset/pazy_openplastic_candidate'
    out = ROOT / 'data/dataset/v1.0.1'
    if out.exists():
        raise SystemExit('v1.0.1 already exists; published dataset versions must not be overwritten')
    manifest = json.loads((candidate / 'manifest.json').read_text())
    for name, info in manifest['files'].items():
        assert sha(candidate / name) == info['sha256'], f'Candidate checksum mismatch: {name}'
    audit = json.loads((candidate / 'audit.json').read_text())
    assert audit['overlap_policy'] == 'archive_pazy_shared_doi_polymer'
    rows = [json.loads(line) for line in (candidate / 'combined.jsonl').open()]
    opt = [r['data'] for r in rows if r['record_type'] == 'openplastic_optimum']
    pairs = [r['data'] for r in rows if r['record_type'] == 'openplastic_comparison']
    pazy = [r for r in rows if r['record_type'] == 'pazy_assay']
    assert len(rows) == len(opt) + len(pairs) + len(pazy)
    out.mkdir()
    write_lines(out / 'optimal_temperature.jsonl', opt)
    write_lines(out / 'temperature_pairs.jsonl', pairs)
    write_lines(out / 'pazy_assays.jsonl', pazy)
    shutil.copyfile(candidate / 'combined.jsonl', out / 'combined.jsonl')
    schema = json.loads((ROOT / 'data/dataset/v1.0/feature_schema.json').read_text())
    for key, entry in schema['input_features'].items():
        for label, records in [('optimal', opt), ('pairs', pairs)]:
            entry['completeness_' + label] = round(sum(r['features'].get(key) is not None for r in records) / len(records), 4)
    write_json(out / 'feature_schema.json', schema)
    old = json.loads((ROOT / 'data/dataset/v1.0/metadata.json').read_text())
    op = {r['paper_id'] for r in opt}
    pp = {r['paper_id'] for r in pairs}
    meta = {'dataset_version': 'v1.0.1', 'protocol_version': 'v1.0',
            'generated_utc': datetime.now(timezone.utc).isoformat(),
            'source': old['source'],
            'supplementary_source': {'name': 'PAZY', 'schema_version': '4.2', 'licence': None,
                                     'usage': 'Supplementary evidence only; excluded from training and scoring by the benchmark loader.'},
            'counts': {'optimal_records': len(opt), 'pairwise_records': len(pairs),
                       'papers_optimal': len(op), 'papers_pairs': len(pp), 'papers_union': len(op | pp),
                       'papers_in_both': len(op & pp),
                       'enzymes': len({r['enzyme_id'] for r in opt + pairs} - {None}),
                       'polymers': len({r['polymer'] for r in opt} - {None}),
                       'pazy_supplementary_assays': len(pazy), 'combined_evidence_records': len(rows)},
            'changes': {'exact_comparison_duplicates_removed': 9, 'pazy_overlap_assays_archived': audit['overlap_records_archived'],
                        'overlap_policy': audit['overlap_policy'], 'new_pazy_benchmark_labels': 0},
            'provenance': {'candidate_manifest_sha256': sha(candidate / 'manifest.json'),
                           'audit_directory': '../pazy_openplastic_candidate', 'input_checksums': audit['source_checksums']}}
    (out / 'README.md').write_text('''# Dataset v1.0.1

v1.0.1 combines deduplicated OpenPlastic v1.0 benchmark labels with supplementary PAZY evidence. Scoring protocol remains v1.0. Historical v1.0 data and results are unchanged.

| File | Records | Use |
|---|---:|---|
| optimal_temperature.jsonl | 899 | Scored optimum labels |
| temperature_pairs.jsonl | 12,418 | Scored temperature preferences |
| pazy_assays.jsonl | 1,489 | Supplementary assays, not benchmark labels |
| combined.jsonl | 14,806 | Typed union of the three record types |

Nine exact OpenPlastic comparison duplicates were removed. The OpenPlastic payloads and IDs are otherwise preserved. 6,251 PAZY assays sharing normalized DOI and broad polymer family with OpenPlastic were moved to the [overlap archive](../pazy_openplastic_candidate/excluded_overlaps.jsonl). This broad rule can exclude different assays; it does not confirm identical experiments.

The [audit](../pazy_openplastic_candidate/README.md) records the comparison and [provenance](../pazy_openplastic_candidate/manifest.json) identifies the inputs. `combined.jsonl` and `pazy_assays.jsonl` use the typed envelope described in that audit. The combined file is an alternative representation, not extra observations to append to the other three files.

PAZY temperatures are assay conditions, not demonstrated optima. PAZY assays are not loaded into benchmark training, splits, evaluation or embeddings. No optimum or pairwise labels were inferred from their free text. Treat use of this supplement by submissions as external data and assess paper-level leakage. The scored files retain the v1.0 label definitions and null handling.

OpenPlastic data: CC BY 4.0, PlasticDB release 2026.48; see metadata.json for citation. PAZY's supplied export has no licence declaration; the OpenPlastic licence is not applied to PAZY.

Regenerate this release in a fresh checkout using `python scripts/build_v1_0_1.py`, then `python scripts/make_splits.py --version v1.0.1` and `python scripts/make_statistics.py --version v1.0.1`. The builder verifies the candidate manifest and refuses to overwrite an existing release.
''')
    meta['files'] = {p.name: {'sha256': sha(p), 'bytes': p.stat().st_size} for p in sorted(out.iterdir())}
    emb = ROOT / 'data/features/enzyme_embeddings.parquet'
    meta['files']['../../features/enzyme_embeddings.parquet'] = {'sha256': sha(emb), 'bytes': emb.stat().st_size}
    write_json(out / 'metadata.json', meta)
    print(json.dumps(meta['counts'], indent=2))


if __name__ == '__main__':
    build()
