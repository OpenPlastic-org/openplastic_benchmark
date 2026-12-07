"""Build a lossless, typed PAZY/OpenPlastic union for review (stdlib only)."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import unquote


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def doi(value):
    return re.sub(r'^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)', '', unquote(value or '').strip(), flags=re.I).lower()


def family(value):
    # Broad families locate overlap groups, not confirmed duplicate assays.
    return {'PUR': 'PU', 'Impranil': 'PU', 'PLLA': 'PLA', 'PLA Blend': 'PLA',
            'PHB': 'PHA', 'PHBV': 'PHA', 'PHO': 'PHA', 'Nylon 6': 'PA',
            'Nylon 66': 'PA', 'Nylon oligomer': 'PA', 'PBAT-Blend': 'PBAT'}.get(value, value)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def write_lines(path, rows):
    with path.open('w') as f:
        for row in rows:
            f.write(canonical(row) + '\n')


def build(pazy, source, out, remove_overlaps=False):
    out.mkdir(parents=True, exist_ok=True)
    parents = json.loads(pazy.read_text())
    rows, duplicates, seen = [], [], {}
    source_files = [pazy, source / 'optimal_temperature.jsonl', source / 'temperature_pairs.jsonl']

    def add(kind, payload, provenance, paper, polymer, key_payload=None):
        key = canonical([kind, payload if key_payload is None else key_payload])
        if key in seen:
            kept = seen[key]
            kept['provenance'].append(provenance)
            duplicates.append({'retained_id': kept['id'], 'removed_occurrence': provenance,
                               'reason': 'Identical full payload (OpenPlastic row id excluded only).'})
            return
        row = {'id': kind + '_' + hashlib.sha256(key.encode()).hexdigest(), 'record_type': kind,
               'doi_normalized': doi(paper) or None, 'polymer_family_for_review': family(polymer),
               'provenance': [provenance], 'data': payload}
        seen[key] = row
        rows.append(row)

    for filename, kind in [('optimal_temperature.jsonl', 'openplastic_optimum'),
                           ('temperature_pairs.jsonl', 'openplastic_comparison')]:
        for line, raw in enumerate((source / filename).read_text().splitlines(), 1):
            r = json.loads(raw)
            add(kind, r, {'source': 'openplastic_v1.0', 'file': filename, 'line': line, 'source_id': r['id']},
                r.get('doi'), r.get('polymer'), {k: v for k, v in r.items() if k != 'id'})
    for index, parent in enumerate(parents):
        context = {k: v for k, v in parent.items() if k != 'assays'}
        for ai, assay in enumerate(parent['assays']):
            add('pazy_assay', {'protein_reference': context, 'assay': assay},
                {'source': 'pazy', 'file': pazy.name, 'parent_index': index, 'assay_index': ai,
                 'protein_id': parent['protein_id']}, parent['literature_doi'], assay.get('substrate'))

    papers = defaultdict(lambda: defaultdict(list))
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        src = 'pazy' if r['record_type'] == 'pazy_assay' else 'openplastic'
        if r['doi_normalized']:
            papers[r['doi_normalized']][src].append(r['id'])
            if r['polymer_family_for_review']:
                groups[(r['doi_normalized'], r['polymer_family_for_review'])][src].append(r['id'])
    overlaps = [{'doi': d, 'polymer_family': p, 'pazy_ids': g['pazy'], 'openplastic_ids': g['openplastic'],
                 'decision': 'retain_pending_review', 'reason': 'Shared DOI and broad polymer family; enzyme/assay identity unverified.'}
                for (d, p), g in sorted(groups.items()) if g['pazy'] and g['openplastic']]
    paper_report = [{'doi': d, 'pazy_records': len(g['pazy']), 'openplastic_records': len(g['openplastic']),
                     'coverage': 'shared' if g['pazy'] and g['openplastic'] else ('pazy_only' if g['pazy'] else 'openplastic_only')}
                    for d, g in sorted(papers.items())]
    overlap_ids = {i for g in overlaps for i in g['pazy_ids']}
    excluded = [r for r in rows if remove_overlaps and r['id'] in overlap_ids]
    rows = [r for r in rows if not (remove_overlaps and r['id'] in overlap_ids)]
    if remove_overlaps:
        for group in overlaps:
            group['decision'] = 'pazy_archived_openplastic_retained'
    counts = Counter(r['record_type'] for r in rows)
    assays = [a for p in parents for a in p['assays']]
    audit = {'status': 'pending_user_approval',
             'input_counts': {'pazy_protein_reference_entries': len(parents), 'pazy_assays': len(assays),
                              **{f.name: sum(1 for _ in f.open()) for f in source_files[1:]}},
             'output_counts': dict(counts), 'combined_records': len(rows),
             'overlap_policy': 'archive_pazy_shared_doi_polymer' if remove_overlaps else 'retain',
             'overlap_records_archived': len(excluded),
             'exact_duplicate_occurrences_removed': len(duplicates),
             'cross_source_duplicates_confirmed': 0,
             'paper_coverage': dict(Counter(r['coverage'] for r in paper_report)),
             'shared_paper_polymer_review_groups': len(overlaps),
             'pazy_records_in_review_groups': len({i for g in overlaps for i in g['pazy_ids']}),
             'pazy_missing_temperature': sum(a['conditions'].get('temperature_c') is None for a in assays),
             'pazy_missing_ph': sum(a['conditions'].get('ph') is None for a in assays),
             'pazy_substrates': dict(Counter(a.get('substrate') for a in assays)),
             'source_checksums': {str(p): sha(p) for p in source_files},
             'limitations': ['Cross-source assay identity cannot be confirmed: PAZY lacks enzyme sequences and a mapping to OpenPlastic enzyme IDs.',
                            ('Shared DOI and polymer family is not proof of a duplicate. Matching PAZY records are archived by user-requested overlap policy; distinct assays may be excluded.' if remove_overlaps else 'Shared DOI or polymer family is not proof of a duplicate. All uncertain matches are retained.'),
                            'PAZY assay temperatures are not optimum labels. No new benchmark labels, splits or embeddings were inferred.',
                            'PAZY licence is not specified in the supplied export; no combined licence is asserted.',
                            'This union contains heterogeneous evidence, not independent experiments or a drop-in benchmark release.']}
    write_lines(out / 'combined.jsonl', rows)
    write_lines(out / 'excluded_overlaps.jsonl', excluded)
    write_lines(out / 'overlap_review.jsonl', overlaps)
    write_json(out / 'duplicates.json', duplicates)
    write_json(out / 'paper_comparison.json', paper_report)
    write_json(out / 'audit.json', audit)
    report = f'''# PAZY + OpenPlastic data audit — approval pending

This candidate combines the supplied PAZY export with frozen OpenPlastic v1.0. Original files are unchanged.

| Record type | Input | Retained |
|---|---:|---:|
| OpenPlastic optima | {audit['input_counts']['optimal_temperature.jsonl']} | {counts['openplastic_optimum']} |
| OpenPlastic comparisons | {audit['input_counts']['temperature_pairs.jsonl']} | {counts['openplastic_comparison']} |
| PAZY assays | {len(assays)} | {counts['pazy_assay']} |
| Combined | {sum(audit['input_counts'][k] for k in ['optimal_temperature.jsonl', 'temperature_pairs.jsonl', 'pazy_assays'])} | {len(rows)} |

PAZY contains {len(parents)} protein/reference entries; these are not necessarily distinct proteins.
Exact duplicate occurrences removed: **{len(duplicates)}**. Their source locations remain attached to retained rows and listed in `duplicates.json`.
Confirmed cross-source duplicates: **0** (identity is unresolved, not evidence of no overlap).

Input paper coverage by normalized DOI: {canonical(audit['paper_coverage'])}.
There are **{len(overlaps)} shared paper/polymer-family groups**, covering **{audit['pazy_records_in_review_groups']} PAZY assays before overlap filtering**. **{len(excluded)} assays were moved to `excluded_overlaps.jsonl`**. These are policy exclusions, not confirmed duplicate experiments. See `overlap_review.jsonl` and `paper_comparison.json`.

Input PAZY assays missing temperature: {audit['pazy_missing_temperature']}; missing pH: {audit['pazy_missing_ph']}.

## Matching and preservation

DOIs are trimmed, URL-decoded, stripped of DOI URL prefixes and lowercased for paper matching. Broad polymer families (PUR/PU, PLA/PLLA, PHA/PHB/PHBV/PHO, PA/nylons) locate overlap groups; when overlap removal is enabled, PAZY members are archived and OpenPlastic members retained; original polymer values remain intact. No fuzzy enzyme-name matching or cross-database numeric-ID matching is used.

Only identical full records within a record type are deduplicated. For OpenPlastic, only its row `id` is excluded from equality; each original ID is retained in provenance. For PAZY, the full parent context and full assay must match. Different conditions, measurements, evidence or protein context remain separate at the exact-deduplication stage. The subsequent optional overlap filter removes all PAZY records in shared DOI/polymer-family groups, regardless of these differences.

`combined.jsonl` uses a typed envelope: `id` (content hash), `record_type`, `doi_normalized`, `polymer_family_for_review`, `provenance`, and `data`. OpenPlastic payloads remain in `data`; PAZY payloads contain `protein_reference` and `assay`. Provenance locates every input occurrence (JSONL lines are one-based; PAZY indices are zero-based). Missing fields and values are preserved without imputation.

## Limits requiring approval

''' + '\n'.join('- ' + s for s in audit['limitations']) + '''

Review this candidate using the overlap policy recorded in `audit.json`. The combined file and overlap archive together preserve all source evidence. Approval does not establish cross-source assay equivalence. A future benchmark release requires curated enzyme/assay mapping and validated temperature labels, followed by new splits.

## Reproduce

```bash
python3 scripts/merge_pazy.py --pazy '/Users/cola/Downloads/pazy_polymer_assays (5).json' OVERLAP_FLAG
```

`audit.json` contains machine-readable counts and source checksums; `manifest.json` verifies the generated JSON/JSONL files. The combined file and overlap archive preserve all supplied assay fields and parent metadata. No publication or benchmark activation has been performed.
'''
    (out / 'README.md').write_text(report.replace(' OVERLAP_FLAG', ' --remove-overlaps' if remove_overlaps else ''))
    all_rows = rows + excluded
    occurrences = sum(len(r['provenance']) for r in all_rows)
    assert occurrences == len(assays) + sum(audit['input_counts'][f.name] for f in source_files[1:])
    assert len({r['id'] for r in all_rows}) == len(all_rows)
    assert not remove_overlaps or not overlap_ids.intersection(r['id'] for r in rows)
    write_json(out / 'validation.json', {'result': 'passed', 'input_occurrences_accounted_for': occurrences,
                                       'combined_records': len(rows), 'archived_records': len(excluded),
                                       'checks': ['Complete provenance count', 'Unique IDs across combined and archive',
                                                  'No flagged PAZY overlap remains when removal enabled']})
    artifacts = ['combined.jsonl', 'excluded_overlaps.jsonl', 'overlap_review.jsonl', 'duplicates.json',
                 'paper_comparison.json', 'audit.json', 'validation.json', 'README.md']
    write_json(out / 'manifest.json', {'status': 'pending_user_approval', 'schema_version': 'typed_union_1',
                                     'sources': audit['source_checksums'],
                                     'files': {name: {'sha256': sha(out / name), 'bytes': (out / name).stat().st_size}
                                               for name in artifacts}})
    return audit


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pazy', type=Path, required=True)
    parser.add_argument('--source', type=Path, default=Path('data/dataset/v1.0'))
    parser.add_argument('--output', type=Path, default=Path('data/dataset/pazy_openplastic_candidate'))
    parser.add_argument('--remove-overlaps', action='store_true', help='Archive PAZY assays sharing DOI and polymer family with OpenPlastic.')
    args = parser.parse_args()
    print(json.dumps(build(args.pazy, args.source, args.output, args.remove_overlaps), indent=2))
