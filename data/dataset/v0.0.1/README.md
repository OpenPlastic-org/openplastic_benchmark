# Dataset v0.0.1 (trial release)

v0.0.1 is a **trial-run designation** (0.x = not yet a stable release): it
extends the PlasticDB-derived v1.0.1-prepazy corpus with **all validated
PAZY temperature-series labels** under a condition-aware (v2) extraction standard,
including series from PAZY-only papers outside the previous benchmark paper
universe. Scoring protocol remains v1.0. All earlier releases, splits and results
are unchanged and frozen.

| File | Records | Use |
|---|---:|---|
| optimal_temperature.jsonl | 925 | Scored optimum labels (899 inherited + 26 PAZY series) |
| temperature_pairs.jsonl | 12803 | Scored temperature preferences (12418 inherited + 385 PAZY series) |
| pazy_assays.jsonl | 1,489 | Supplementary assays, not benchmark labels |
| combined.jsonl | typed union | Includes provenance for every derived label |

## What changed vs v1.0.1

- **Paper universe restriction removed**: PAZY series whose DOI does not belong to
  a benchmark paper now enter as new paper identities `paper_pazy_001..007`
  (paper_year is unavailable in the PAZY export and left null; it is not a model
  feature). Benchmark-paper series reuse their existing `paper_id`.
- **Stricter experiment definition**: an experiment is one (protein, DOI, pH,
  duration, enzyme preparation, substrate loading, substrate, material
  form/morphology/particle size/crystallinity/pretreatment, polymer subtype)
  temperature series. Unrelated experiments are never merged merely because
  protein, DOI, metric and unit agree — v1's looser grouping merged condition
  fingerprints (67 of 320 numeric series) and analytes (132 of 340).
- **One experiment, one label set**: co-product readouts (e.g. MHET/TPA/total,
  mass loss + product concentration) of one experiment are deduplicated; labels
  come from a deterministically elected primary readout, with all readout peaks
  and their agreement recorded in `combined.jsonl` provenance.
- **Direction audit**: only metric types in an explicit higher-is-better allowlist
  (specific/relative activity, product concentration/amount/release rate,
  conversion, mass loss, MW reduction, product-coupled fluorescence) are usable;
  `other` metrics are excluded as direction-ambiguous. Inequality qualifiers
  (`<`, `>`) and negative values are excluded; `~` (approximate) values are kept.
- **Optimum standard**: >= 3 distinct temperatures, replicates averaged, unique
  exact maximum; boundary maxima included and flagged (`optimum_type` in
  provenance); exact ties yield no optimum.
- **Corrections of v1.0.1 PAZY labels** (v1.0.1 itself stays frozen): v1 merged
  unrelated experiments, manufacturing two boundary maxima — paper_0405 peak
  50 °C is corrected to the interior peak 60 °C, paper_0570 peak 30 °C to the
  interior peak 37 °C. v0.0.1 carries only the v2 labels.

## Limitations of the inherited labels (documented, not silently modified)

- PlasticDB-derived `A_reported`/`B_sweep` rows carry no `tested_temperatures`;
  their optimum definition is inherited verbatim from v1.0.
- PAZY series temperatures are kept verbatim, so series labels can sit off the
  20–90 °C recommendation grid (as in v1.0.1, e.g. 37 °C, 65 °C); predictions are
  scored on the grid with the protocol tolerance.
- The 7 new papers have no `paper_year` (unavailable in the PAZY export).
- The PAZY export has no licence declaration; the OpenPlastic licence is not
  applied to PAZY-derived content.
- Condition components missing from PAZY curation form their own experiment
  groups rather than wildcard-matching: possibly-identical experiments may stay
  split when curation is incomplete (conservative; never merged).

## Regeneration

```
python tools/extract_pazy_labels_v2.py
python tools/build_v0_0_1.py
python tools/make_splits.py --version v0.0.1
python tools/make_statistics.py --version v0.0.1
```

The builder refuses to overwrite an existing release. `metadata.json` carries the
sha256 manifest of every shipped file.
