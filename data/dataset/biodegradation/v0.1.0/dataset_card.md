# Biodegradation percentage v0.1.0

This is an independent task. Temperature and pH datasets, schemas, configurations,
splits, models and results are not modified.

## Labels and endpoints

Each retained row is an explicitly numeric, finite percentage in [0,100] attached
to a known enzyme sequence, a polymer, and a source paper. Missing labels, prose-only
claims, intervals/inequalities, rates, arbitrary fractions, relative activity,
molecular-weight change, product composition, concentration, CO2 concentration and
unclassified percentages are not converted into degradation ratios. Approximate
point estimates and digitized numeric values are retained and documented.

- **Mass loss:** PlasticDB `weight_loss` and PAzY `mass_loss_percent`, percent units.
- **Depolymerization:** PlasticDB `depolymerization_extent` and PAzY
  `depolymerization_percent`, percent units.
- **Conversion:** PAzY `conversion_percent`, percent units; kept separate from the
  other endpoints. `wt%` conversion entries are excluded rather than merged across
  unspecified denominators.

Source measurement types are the semantic authority; no label is inferred from
narrative text. Text is used conservatively to exclude bounds, relative activity and
control descriptions. This can exclude valid treatment results whose descriptions
also mention negative controls. It does not turn control values into enzyme labels.
Cell-based records are excluded. Sequences must have at least 30 residues, allowed
protein symbols, and at least 90% canonical amino acids. Polymer types include
homopolymers, copolymers, blends and formulations as identified by PlasticDB.

The extraction audit is `metadata.json`; candidate-level exclusions are in
`exclusions.jsonl`. `measurements.jsonl` preserves source IDs, endpoint type, original
numeric label and evidence text so every decision can be reviewed. These provenance
fields are never passed to the model.

## Source linkage and duplication

PlasticDB observations join experiments, interactions, proteins/variants, polymers
and references by their native IDs. PAzY records come from the complete 7,740-assay
local export, including overlap records archived by the temperature task. PAzY
sequences are attached only when an exact normalized protein name identifies one
sequence within the same normalized DOI. Ambiguous or missing matches are excluded;
no cross-database numeric IDs or fuzzy sequence/name inference is used.

DOIs define the shared paper grouping across both sources. Where a paper/polymer
pair has usable PlasticDB labels, PAzY rows for that pair are conservatively excluded
across endpoints to avoid double-counting overlapping database extractions. This is
an overlap policy, not proof that every excluded assay is a duplicate. Within a
source, repeated identical assay/endpoint/sequence/polymer/time/value labels are
collapsed. Distinct conditions are not collapsed across experiments; time remains
provenance only. Published upstream sequence PCs are joined by exact sequence and
used only where the join is unambiguous.

## Evaluation and interpretation

One global set of three repeated five-fold paper partitions is frozen in
`splits/biodegradation/v0.1.0/cross_paper.json`. Splits balance endpoint paper coverage,
not label values. Every endpoint is fitted and scored independently on these folds.
MAE and RMSE use percentage points, R² is dimensionless, and Score = 100 − MAE.
Metrics are computed from pooled OOF predictions within each repeat and then
averaged. Repeat spread describes split sensitivity, not a confidence interval.
Paper-macro MAE is an additional diagnostic; no metric is pooled across incompatible
endpoints.

Conversion is exploratory: six papers, with 1,296 of 1,310 retained labels from one
paper. A high record-level score would not establish generalization across diverse
papers. All endpoints omit assay conditions, especially reaction duration, so the
same sequence/polymer input can legitimately have different labels. These models do
not predict intrinsic enzyme efficiency or a degradation ratio at a specified time.
Paper-disjoint evaluation is not sequence-disjoint evaluation.

## Reproduction and licensing

`tools/build_biodegradation_dataset.py` reads the local PlasticDB CSV export from
`../openplastic/dataset/` and the supplied PAzY export under
`dataset/ph/v0.2.0/ph_assays.jsonl`. Source SHA-256 hashes are in `metadata.json`.
The builder does not alter either source and refuses to overwrite an existing
measurements file (use a fresh `--out` directory for reproduction). Generate splits only once with
`tools/make_biodegradation_splits.py`; it refuses to overwrite existing splits.
All Python commands use `.venv/bin/python` from the repository root.

PlasticDB-derived data retain CC BY 4.0 attribution (Gambarini et al., PlasticDB,
Database 2022:baac008). The supplied PAzY export has no stated licence; no combined
licence is asserted. Code is MIT.
