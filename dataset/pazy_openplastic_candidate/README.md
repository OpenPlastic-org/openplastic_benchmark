# PAZY + OpenPlastic data audit — approval pending

This candidate combines the supplied PAZY export with frozen OpenPlastic v1.0. Original files are unchanged.

| Record type | Input | Retained |
|---|---:|---:|
| OpenPlastic optima | 899 | 899 |
| OpenPlastic comparisons | 12427 | 12418 |
| PAZY assays | 7740 | 1489 |
| Combined | 21066 | 14806 |

PAZY contains 639 protein/reference entries; these are not necessarily distinct proteins.
Exact duplicate occurrences removed: **9**. Their source locations remain attached to retained rows and listed in `duplicates.json`.
Confirmed cross-source duplicates: **0** (identity is unresolved, not evidence of no overlap).

Input paper coverage by normalized DOI: {"openplastic_only":267,"pazy_only":81,"shared":120}.
There are **102 shared paper/polymer-family groups**, covering **6251 PAZY assays before overlap filtering**. **6251 assays were moved to `excluded_overlaps.jsonl`**. These are policy exclusions, not confirmed duplicate experiments. See `overlap_review.jsonl` and `paper_comparison.json`.

Input PAZY assays missing temperature: 319; missing pH: 493.

## Matching and preservation

DOIs are trimmed, URL-decoded, stripped of DOI URL prefixes and lowercased for paper matching. Broad polymer families (PUR/PU, PLA/PLLA, PHA/PHB/PHBV/PHO, PA/nylons) locate overlap groups; when overlap removal is enabled, PAZY members are archived and OpenPlastic members retained; original polymer values remain intact. No fuzzy enzyme-name matching or cross-database numeric-ID matching is used.

Only identical full records within a record type are deduplicated. For OpenPlastic, only its row `id` is excluded from equality; each original ID is retained in provenance. For PAZY, the full parent context and full assay must match. Different conditions, measurements, evidence or protein context remain separate at the exact-deduplication stage. The subsequent optional overlap filter removes all PAZY records in shared DOI/polymer-family groups, regardless of these differences.

`combined.jsonl` uses a typed envelope: `id` (content hash), `record_type`, `doi_normalized`, `polymer_family_for_review`, `provenance`, and `data`. OpenPlastic payloads remain in `data`; PAZY payloads contain `protein_reference` and `assay`. Provenance locates every input occurrence (JSONL lines are one-based; PAZY indices are zero-based). Missing fields and values are preserved without imputation.

## Limits requiring approval

- Cross-source assay identity cannot be confirmed: PAZY lacks enzyme sequences and a mapping to OpenPlastic enzyme IDs.
- Shared DOI and polymer family is not proof of a duplicate. Matching PAZY records are archived by user-requested overlap policy; distinct assays may be excluded.
- PAZY assay temperatures are not optimum labels. No new benchmark labels, splits or embeddings were inferred.
- PAZY licence is not specified in the supplied export; no combined licence is asserted.
- This union contains heterogeneous evidence, not independent experiments or a drop-in benchmark release.

Review this candidate using the overlap policy recorded in `audit.json`. The combined file and overlap archive together preserve all source evidence. Approval does not establish cross-source assay equivalence. A future benchmark release requires curated enzyme/assay mapping and validated temperature labels, followed by new splits.

## Reproduce

```bash
python3 tools/merge_pazy.py --pazy '/Users/cola/Downloads/pazy_polymer_assays (5).json' --remove-overlaps
```

`audit.json` contains machine-readable counts and source checksums; `manifest.json` verifies the generated JSON/JSONL files. The combined file and overlap archive preserve all supplied assay fields and parent metadata. No publication or benchmark activation has been performed.
