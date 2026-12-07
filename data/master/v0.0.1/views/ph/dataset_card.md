# Optimal-pH dataset v0.2.0 (trial)

Combined complete-source release of the OpenPlastic **optimal pH** task. Independent of
the temperature benchmark: separate files, splits, protocol and leaderboard; no
temperature file is touched. Version 0.x signals trial status. v0.2.0 extends v0.1.0
with (1) condition-matched pH series reconstructed from PlasticDB `observations.csv`
(new `B_plasticdb_series` labels + pairs), (2) PAZY comparisons from ALL eligible
readouts of an experiment (not only the elected primary), and (3) an auxiliary
activity-at-pH export from both databases.

## Sources and label semantics

| label_source | source | rows | semantics |
|---|---|---:|---|
| `A_reported` | PlasticDB 2026.48 (CC BY 4.0), `experiments.properties.optimal_ph` | 469 | optimal pH explicitly reported by the study |
| `B_plasticdb_series` | PlasticDB 2026.48 (CC BY 4.0), `observations.csv` condition-matched pH series | 1149 | unique maximum of replicate-averaged means over >= 3 distinct assay pH values within ONE setting |
| `C_pazy_series` | PAZY (licence undeclared), activity-vs-pH sweeps | 365 | unique maximum of replicate-averaged means over >= 3 distinct pH values from ONE experiment (v2 condition-aware standard with pH swept; single assay pH values are never interpreted as optima) |
| pairs | PAZY sweeps + PlasticDB series | 21443 | within-setting preferences; `comparison_weight` normalised so one experiment (PAZY) / one setting (PlasticDB) keeps one vote total |

### PlasticDB series (B_plasticdb_series, new in v0.2.0)

- Mirror of the temperature benchmark's comparable-observation pipeline
  (openplastic/prediction/build_dataset.py): the same 13-type higher-is-better readout
  allowlist (monomer_released, weight_loss, activity_detected, ...), the same
  comparable group (paper | readout | unit | effective time), and the same setting key
  (group x interaction x assay temperature x substrate_form x method_category) - with
  assay pH as the SWEPT variable. Unrelated experiments are never merged.
- Per-(setting, pH) cell values are replicate-AVERAGED means. This deliberately deviates
  from the temperature pipeline's per-cell max, which is replicate-count biased (the max
  of n replicates grows with n, favouring the pH value that happens to have more
  replicates in a pairwise comparison).
- Optima require >= 3 distinct pH values and a UNIQUE maximum; boundary maxima are
  included and flagged `optimum_type` (matching the C_pazy_series standard; the
  temperature pipeline kept interior peaks only). Near-ties (runner-up within 1 %) are
  flagged. Optima are deduplicated on (interaction_id, best_ph), the temperature
  build_labels rule; pairs are not deduplicated across settings (they are
  within-setting evidence).
- Negative values are excluded as unphysical; experiments whose interaction is missing
  drop out (same attrition as A_reported). 63 of the 1149 B optima re-derive a pH
  that the same interaction also reports as an A optimum; both rows are kept (different
  label semantics, flagged `provenance.cross_source_optimum`), mirroring the
  temperature benchmark, which also keeps A and B rows side by side.
- CONCENTRATION WARNING: the B source is dominated by one systematic screening study -
  paper_1551 (10.1038/s41467-026-78471-3, computational PET-hydrolase design)
  contributes 717 of the 1149 B optima and 9230 of the
  17022 B pairs, mostly 4-point series over 519 designed variants. The paper-macro
  metric weights papers equally, but the micro metrics see this study's label
  distribution.

### PAZY series (C_pazy_series, extended in v0.2.0)

- PAZY experiments group assays that share protein, DOI, temperature, duration, enzyme
  preparation, substrate loading, substrate, material
  form/morphology/particle size/crystallinity/pretreatment and polymer subtype; only pH
  varies. Readouts restricted to a higher-is-better allowlist; qualifier inequalities
  (<, >) excluded; approximate (~) values kept; negative values excluded.
- v0.2.0 exports comparisons from EVERY eligible readout of an experiment
  (`provenance.readout_rank`, rank 1 = the elected primary), not only the primary:
  4421 C pairs (3491 primary + 930 secondary-readout).
  The comparison weight changes from 1/n_pairs_of_primary to
  1/n_pairs_of_experiment so an experiment still carries one vote total. Optima still
  come from the primary readout only.
- Boundary maxima are included and flagged `optimum_type`; near-ties flagged
  `near_tie`. 193
  of 365 PAZY optima are boundary maxima: the true peak may lie outside the swept
  range.

## Auxiliary activity file (ph_activity.jsonl, new in v0.2.0)

Every structurally valid numeric activity measurement at a known assay pH from BOTH
databases, averaged over replicates: 7328 PAZY records + 40651 PlasticDB
records = 47979 rows. Single-pH experiments are included. Rows carry
`direction_class`: `higher_is_better` for allowlisted readouts, `direction_unestablished`
for types whose sign convention is not established (categorical activity, kinetic
parameters, material-property changes, ...). These records are AUXILIARY learning
material and provenance; they are never optimal-pH labels, never scored, and never
enter the splits. In v0.2.0 they are used downstream only through the pairwise file
(where direction IS established); a future protocol may admit them as auxiliary
training signal, which would require an evaluator API change and a new protocol
version.

## Provenance and licensing

- PlasticDB release 2026.48, CC BY 4.0 (citation in metadata.json). A- and B-type rows
  trace to `interaction_<n>` ids; features derive from the same pipeline as the
  temperature benchmark.
- PAZY export, schema 4.2, **no licence declaration** - the OpenPlastic licence is NOT
  applied to PAZY-derived rows. Every PAZY row traces to assay ids in
  `ph_assays.jsonl` (provenance preserved verbatim). The complete supplied export is
  included: 355 of 365 optima and
  3997 of 4421 pairs come from the
  pool the TEMPERATURE benchmark archived under its DOI+polymer overlap policy
  (`in_temperature_overlap`); without them the PAZY contribution would be 8 optima and
  431 pairs - not a benchmark.
- 50 PAZY-only DOIs were re-mapped onto their PlasticDB paper identities
  where one exists, so both sources share one paper_id per DOI.
- Cross-database duplication is controlled at the paper level (one paper_id per DOI
  across sources) and flagged at the record level (`cross_source_optimum`); the splits
  are paper-grouped, so no paper contributes labels to both sides of a fold.

## Sequences

- A- and B-type rows join `proteins.csv`/`protein_variants.csv` directly by id (the
  temperature benchmark's own mechanism).
- PAZY payloads carry no sequences. A PAZY row carries a sequence only when its
  normalized protein name matches exactly one PlasticDB protein sequence within the same
  DOI (flagged in provenance; no fuzzy matching). Everything else is null.
- Consequence: the task is sequence-optional. Features must not require sequences.

## Known limitations

- 1983 optima over 301 papers. Label concentration is real: two PAZY
  papers hold ~90 % of the PAZY optima, and paper_1551 dominates the PlasticDB series
  (see above). Per-fold numbers will vary.
- Many PlasticDB pH optima are characterized on model substrates (e.g. pNP esters);
  `provenance.reported_substrate` records the characterized substrate, `plastic` the
  interaction's polymer.
- PlasticDB series inherit the temperature pipeline's setting granularity: buffer is
  NOT part of the setting key (two experiments that differ only in buffer may be merged
  as replicates), and features come from one representative experiment row per setting.
- Tm features: measured values only plus the temperature release's sequence-based
  estimates (joined by enzyme_id); no new imputation was fitted for pH.
- Buffer is free text and heterogeneous.
- PAZY paper_year is unavailable in the export (null; not a model feature).
- PAZY licence undeclared (see above).

## Regeneration

```
python tools/extract_pazy_ph_labels.py --all-readouts     --activity-out dataset/pazy_openplastic_candidate/pazy_ph_activity.jsonl
python tools/extract_plasticdb_ph_series.py
python tools/build_ph_dataset.py --version v0.2.0
python tools/make_ph_splits.py --version v0.2.0 --anchor-from v0.1.0
```
