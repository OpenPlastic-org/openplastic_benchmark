# Optimal-pH dataset v0.1.0 (trial)

First release of the OpenPlastic **optimal pH** task. Independent of the temperature
benchmark: separate files, splits, protocol and leaderboard; no temperature file is
touched. Version 0.x signals trial status.

## Sources and label semantics

| label_source | source | rows | semantics |
|---|---|---:|---|
| `A_reported` | PlasticDB 2026.48 (CC BY 4.0), `experiments.properties.optimal_ph` | 469 | optimal pH explicitly reported by the study |
| `C_pazy_series` | PAZY (licence undeclared), activity-vs-pH sweeps | 365 | unique maximum of replicate-averaged means over >= 3 distinct pH values from ONE experiment (v2 condition-aware standard with pH swept; single assay pH values are never interpreted as optima) |
| pairs | PAZY sweeps | 3491 | within-experiment preferences, `comparison_weight = 1/n_pairs` |

- Experiments group assays that share protein, DOI, **temperature**, duration, enzyme
  preparation, substrate loading, substrate, material form/morphology/particle
  size/crystallinity/pretreatment and polymer subtype; only pH varies. Unrelated
  experiments are never merged.
- Readouts restricted to a higher-is-better allowlist (specific activity, product
  concentration, mass loss, ...); qualifier inequalities (<, >) excluded; approximate
  (~) values kept; negative values excluded.
- Boundary maxima are included and flagged `optimum_type` (`boundary_low` /
  `boundary_high` / `interior`); near-ties (runner-up within 1 %) flagged `near_tie`.
  193 of 365
  PAZY optima are boundary maxima: the true peak may lie outside the swept range.
- PlasticDB carries no pH sweeps and PAZY carries no explicit pH optima, so each source
  contributes exactly the label type it can support.

## Provenance and licensing

- PlasticDB release 2026.48, CC BY 4.0 (citation in metadata.json). A-type rows trace to
  `interaction_<n>` ids; features derive from the same pipeline as the temperature
  benchmark.
- PAZY export, schema 4.2, **no licence declaration** - the OpenPlastic licence is NOT
  applied to PAZY-derived rows. Every PAZY row traces to assay ids in
  `ph_assays.jsonl` (provenance preserved verbatim).
- `in_temperature_overlap` marks PAZY assays that the TEMPERATURE benchmark archived
  under its DOI+polymer overlap policy. They are re-included here because PAZY is the
  only pH-sweep source and PlasticDB carries no pH labels that could be duplicated
  (355 of 365 optima and
  3116 of 3491 pairs come from that pool;
  without them the pH task has 8 optima and 431 pairs - not a benchmark).
- 3 PAZY-only DOIs were re-mapped onto their PlasticDB paper identities
  where one exists, so both sources share one paper_id per DOI.

## Sequences

- A-type rows join `proteins.csv`/`protein_variants.csv` directly by id (the temperature
  benchmark's own mechanism).
- PAZY payloads carry no sequences. A PAZY row carries a sequence only when its
  normalized protein name matches exactly one PlasticDB protein sequence within the same
  DOI (flagged in provenance; no fuzzy matching). Everything else is null.
- Consequence: the task is sequence-optional. Features must not require sequences.

## Known limitations

- 834 optima over 228 papers. PAZY optima concentrate on few papers
  (two papers hold ~90 % of them); per-fold numbers will vary.
- Many PlasticDB pH optima are characterized on model substrates (e.g. pNP esters);
  `provenance.reported_substrate` records the characterized substrate, `plastic` the
  interaction's polymer.
- Tm features: measured values only plus the temperature release's sequence-based
  estimates (joined by enzyme_id); no new imputation was fitted for pH.
- Buffer is free text and heterogeneous.
- PAZY paper_year is unavailable in the export (null; not a model feature).
- PAZY licence undeclared (see above).

## Regeneration

```
python tools/extract_pazy_ph_labels.py
python tools/build_ph_dataset.py --version v0.1.0
python tools/make_ph_splits.py --version v0.1.0
```
