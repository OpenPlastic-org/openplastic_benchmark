"""Conservative percentage-label extraction; never modifies source benchmarks."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import re
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
VERSION = 'v0.1.0'
# Native endpoints remain distinct: conversion is not silently called mass loss.
PLASTICDB_TYPES = {'weight_loss': 'mass_loss_percent',
                   'depolymerization_extent': 'depolymerization_percent'}
PAZY_TYPES = {'mass_loss_percent': 'mass_loss_percent',
              'depolymerization_percent': 'depolymerization_percent',
              'conversion_percent': 'conversion_percent'}
CENSORED = re.compile(r'(?:[<>≤≥]|\bat least\b|\bat most\b|\bless than\b|\bmore than\b|\bup to\b)', re.I)
CONTROL = re.compile(r'\b(?:no[- ]enzyme|without (?:the )?enzyme|enzyme[- ]free|heat[- ]inactivated|boiled enzyme|negative control|abiotic control|buffer[- ]only)\b', re.I)
RELATIVE = re.compile(r'\b(?:relative activity|residual activity|of (?:the )?control|of maximum activity|fold[- ](?:increase|change)|product distribution)\b', re.I)
AA = set('ACDEFGHIKLMNPQRSTVWY')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def norm_doi(value):
    v = unquote(str(value or '')).strip().lower()
    v = re.sub(r'^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)', '', v)
    return v if v.startswith('10.') else ''


def norm_name(value):
    return re.sub(r'[^a-z0-9]', '', str(value or '').lower())


def clean_seq(value):
    s = re.sub(r'\s+', '', str(value or '')).upper().rstrip('*')
    if len(s) < 30 or any(a not in AA | set('XBZUO') for a in s):
        return None
    return s if sum(a in AA for a in s) / len(s) >= .9 else None


def number(value):
    try:
        if isinstance(value, bool): return None
        v = float(value)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError): return None


def label(value, unit, qualifier='', description=''):
    """Only explicit finite point percentages, never inferred from prose/ratios."""
    if str(unit).strip().lower() not in {'%', 'percent', 'percentage'}:
        return None, 'incompatible_unit'
    v = number(value)
    if v is None: return None, 'missing_or_non_numeric'
    if not 0 <= v <= 100: return None, 'outside_0_100'
    if CENSORED.search(str(qualifier or '')) or CENSORED.search(str(description or '')):
        return None, 'censored_or_bound'
    if RELATIVE.search(str(description or '')): return None, 'relative_or_product_fraction'
    # Conservative: even descriptions mentioning a separate negative control are
    # excluded rather than attempting to infer which numeric value is the treatment.
    if CONTROL.search(str(description or '')): return None, 'control_or_ambiguous_control'
    return v, None


def read_csv(path):
    with open(path, newline='') as f: return list(csv.DictReader(f))


def build(source: Path, out: Path):
    import pandas as pd
    tables = {n: read_csv(source / (n + '.csv')) for n in
              ['observations', 'experiments', 'interactions', 'proteins',
               'protein_variants', 'plastics', 'references']}
    idx = {n: {r['id']: r for r in rows} for n, rows in tables.items() if n != 'observations'}
    references = idx['references']
    def paper(rid):
        doi = norm_doi(references.get(str(rid), {}).get('doi'))
        return ('doi:' + doi if doi else 'plasticdb:' + str(rid)), doi
    names = defaultdict(set)
    def add_names(pid, seq, values):
        if not seq: return
        for name in values:
            if norm_name(name): names[(pid, norm_name(name))].add(seq)
    for r in tables['proteins']:
        seq = clean_seq(r['sequence'])
        doi = norm_doi(r.get('paper_doi'))
        if doi: add_names('doi:' + doi, seq, [r.get('name'), r.get('uniprot_protein_name')])
    for r in tables['protein_variants']:
        doi = norm_doi(r.get('paper_doi'))
        if doi: add_names('doi:' + doi, clean_seq(r['sequence']), [r.get('variant_name')])
    def identity(interaction):
        if interaction.get('protein_variant_id'):
            p = idx['protein_variants'].get(interaction['protein_variant_id'], {})
            return clean_seq(p.get('sequence')), [p.get('variant_name')]
        p = idx['proteins'].get(interaction.get('protein_id'), {})
        return clean_seq(p.get('sequence')), [p.get('name'), p.get('uniprot_protein_name')]
    for r in tables['interactions']:
        seq, ns = identity(r); add_names(paper(r['paper_id'])[0], seq, ns)
    polymers = {}
    aliases = defaultdict(set)
    for r in tables['plastics']:
        if r.get('kind') not in {'', 'polymer', 'homopolymer', 'copolymer', 'blend', 'formulation'}: continue
        name = r.get('abbreviation') or r.get('name') or r.get('full_name')
        if not name: continue
        polymers[r['id']] = (name, r.get('polymer_class') or None)
        for alias in [name, r.get('name'), r.get('full_name')]:
            if norm_name(alias): aliases[norm_name(alias)].add((name, r.get('polymer_class') or None))
    # Embeddings are joined by exact sequence only, never by cross-source numeric id.
    emb = pd.read_parquet(ROOT / 'data/features/enzyme_embeddings.parquet')
    emb_names = [f'esm_pc{i}' for i in range(16)]  # same protein, no parent-context features
    emb_by_seq = defaultdict(list)
    for _, row in emb.iterrows():
        eid = row['enzyme_id']; kind, _, raw_id = eid.partition('_')
        table = 'proteins' if kind == 'wt' else 'protein_variants'
        seq = clean_seq(idx[table].get(str(int(raw_id)), {}).get('sequence'))
        if seq: emb_by_seq[seq].append([number(row.get(k)) for k in emb_names])
    embedding = {}
    for seq, vectors in emb_by_seq.items():
        # Only unambiguous published sequence vectors; conflicting joins stay missing.
        unique = {tuple(v) for v in vectors}
        if len(unique) == 1: embedding[seq] = list(next(iter(unique)))
    rows, excluded, counts = [], [], Counter()
    def reject(source_name, rid, reason):
        counts[source_name + ':' + reason] += 1
        excluded.append({'source': source_name, 'source_id': rid, 'reason': reason})
    def emit(source_name, rid, pid, doi, seq, poly, endpoint, value, provenance):
        rows.append({'id': source_name.lower() + ':' + str(rid), 'paper_id': pid,
                     'doi': doi or None, 'endpoint': endpoint, 'degradation_percent': value,
                     'enzyme_sequence': seq, 'polymer': poly[0], 'polymer_class': poly[1],
                     'sequence_embedding': embedding.get(seq, [None] * 16),
                     'source': source_name, 'provenance': provenance})
    for o in tables['observations']:
        if o['measurement_type'] not in PLASTICDB_TYPES:
            counts['PlasticDB:incompatible_measurement_type'] += 1; continue
        value, error = label(o['value'], o['unit'], description=o['text_description'])
        if error: reject('PlasticDB', o['id'], error); continue
        e = idx['experiments'].get(o['experiment_id'], {})
        i = idx['interactions'].get(e.get('interaction_id') or o['interaction_id'], {})
        if not i or i.get('experimental_system') == 'whole_organism':
            reject('PlasticDB', o['id'], 'not_identified_cell_free_enzyme'); continue
        seq, _ = identity(i)
        if not seq: reject('PlasticDB', o['id'], 'missing_valid_sequence'); continue
        poly = polymers.get(i.get('plastic_id'))
        if not poly: reject('PlasticDB', o['id'], 'unknown_or_nonpolymer_substrate'); continue
        if CONTROL.search(' '.join(e.get(k, '') for k in ['notes', 'assay_result_notes'])):
            reject('PlasticDB', o['id'], 'control_or_ambiguous_control'); continue
        rid = e.get('paper_id') or i.get('paper_id') or o['paper_id']
        if not rid: reject('PlasticDB', o['id'], 'missing_paper'); continue
        pid, doi = paper(rid)
        emit('PlasticDB', o['id'], pid, doi, seq, poly, PLASTICDB_TYPES[o['measurement_type']], value,
             {'observation_id': o['id'], 'experiment_id': e.get('id'),
              'measurement_type': o['measurement_type'], 'unit': o['unit'],
              'text_description': o['text_description'], 'time_point': o['time_point'],
              'time_point_unit': o['time_point_unit'], 'sequence_source': 'direct_protein_or_variant'})
    # Shared paper/polymer groups are conservatively represented by PlasticDB only.
    # This avoids treating two database extractions of one paper as independent assays.
    overlap = {(r['paper_id'], norm_name(r['polymer'])) for r in rows}
    pazy_file = ROOT / 'data/dataset/ph/v0.2.0/ph_assays.jsonl'
    for line in pazy_file.open():
        raw = json.loads(line); a = raw['data']['assay']; pr = raw['data']['protein_reference']
        doi = norm_doi(raw.get('doi_normalized') or pr.get('literature_doi'))
        pid = 'doi:' + doi
        candidates = names.get((pid, norm_name(pr.get('protein_name'))), set())
        poly_candidates = aliases.get(norm_name(a.get('substrate')), set())
        poly = next(iter(poly_candidates)) if len(poly_candidates) == 1 else None
        for j, m in enumerate(a.get('measurements', [])):
            rid = raw['id'] + ':' + str(j)
            if m.get('metric_type') not in PAZY_TYPES:
                counts['PAzY:incompatible_measurement_type'] += 1; continue
            value, error = label(m.get('value'), m.get('unit'), m.get('qualifier'), m.get('reported_result'))
            if error: reject('PAzY', rid, error); continue
            if not doi: reject('PAzY', rid, 'missing_paper'); continue
            if len(candidates) != 1: reject('PAzY', rid, 'missing_or_ambiguous_sequence_match'); continue
            if poly is None: reject('PAzY', rid, 'unknown_or_ambiguous_polymer'); continue
            if number((a.get('conditions') or {}).get('enzyme_concentration_value')) == 0:
                reject('PAzY', rid, 'zero_enzyme_control'); continue
            if (pid, norm_name(poly[0])) in overlap:
                reject('PAzY', rid, 'shared_paper_polymer_policy'); continue
            emit('PAzY', rid, pid, doi, next(iter(candidates)), poly, PAZY_TYPES[m['metric_type']], value,
                 {'assay_id': raw['id'], 'measurement_index': j, 'measurement_type': m['metric_type'],
                  'unit': m['unit'], 'qualifier': m.get('qualifier'),
                  'text_description': m.get('reported_result'), 'analyte': m.get('analyte'),
                  'sequence_source': 'unique_exact_name_within_doi',
                  'protein_name': pr.get('protein_name'), 'value_is_digitized': m.get('value_is_digitized')})
    # Only exact duplicates at the same source assay/time/endpoint/value are collapsed.
    kept, seen = [], set()
    for r in rows:
        pv = r['provenance']
        key = (r['source'], r['paper_id'], pv.get('experiment_id') or pv.get('assay_id'),
               pv.get('time_point'), pv.get('time_point_unit'), pv.get('analyte'),
               r['endpoint'], r['enzyme_sequence'], r['polymer'], r['degradation_percent'])
        if key in seen: reject(r['source'], r['id'], 'exact_assay_label_duplicate'); continue
        seen.add(key); kept.append(r)
    out.mkdir(parents=True, exist_ok=True)
    rows = sorted(kept, key=lambda r: r['id'])
    with (out / 'measurements.jsonl').open('w') as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + '\n')
    with (out / 'exclusions.jsonl').open('w') as f:
        for r in excluded: f.write(json.dumps(r) + '\n')
    endpoints = {}
    for endpoint in sorted({r['endpoint'] for r in rows}):
        subset = [r for r in rows if r['endpoint'] == endpoint]
        endpoints[endpoint] = {'records': len(subset), 'papers': len({r['paper_id'] for r in subset}),
                               'sources': dict(Counter(r['source'] for r in subset))}
    metadata = {'version': VERSION, 'source_sha256': {str(source / (n + '.csv')): sha(source / (n + '.csv')) for n in tables},
                'pazy_source': str(pazy_file.relative_to(ROOT)), 'pazy_sha256': sha(pazy_file),
                'embeddings_sha256': sha(ROOT / 'data/features/enzyme_embeddings.parquet'),
                'records': len(rows), 'papers': len({r['paper_id'] for r in rows}), 'endpoints': endpoints,
                'exclusions': dict(counts), 'files': {'measurements.jsonl': sha(out / 'measurements.jsonl'),
                                                    'exclusions.jsonl': sha(out / 'exclusions.jsonl')}}
    (out / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(json.dumps({'records': len(rows), 'endpoints': endpoints, 'exclusions': dict(counts)}, indent=2))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--source', type=Path, default=ROOT.parent / 'openplastic/dataset')
    ap.add_argument('--out', type=Path, default=ROOT / 'data/dataset/biodegradation' / VERSION)
    args = ap.parse_args()
    if (args.out / 'measurements.jsonl').exists():
        raise SystemExit('Dataset version already exists; use a new --out directory')
    build(args.source, args.out)
