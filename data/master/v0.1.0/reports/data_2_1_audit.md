# Data 2.1 data audit

Generated: 2026-12-10T19:53:11Z

This report compares the frozen Data 2.0 master (`data/master/v0.0.1`) with the
additive Data 2.1 master (`data/master/v0.1.0`). No model was retrained.

## Record counts

| Task | Before | After | Excluded from view | Papers before | Papers after |
|---|---:|---:|---:|---:|---:|
| temperature | 13,728 | 13,728 | 0 | 394 | 394 |
| ph | 23,426 | 23,426 | 0 | 301 | 301 |
| degradation | 5,243 | 5,243 | 0 | 241 | 241 |

## Feature coverage before/after enrichment

### temperature

| Field | Before | After | Missing after |
|---|---:|---:|---:|
| `enzyme_sequence` | 12,899/13,728 (94.0%) | 13,147/13,728 (95.8%) | 581 |
| `sequence_embedding` | 12,899/13,728 (94.0%) | 12,958/13,728 (94.4%) | 770 |
| `polymer_class` | 0/13,728 (0.0%) | 13,227/13,728 (96.4%) | 501 |
| `polymer_kind` | 0/13,728 (0.0%) | 1,107/13,728 (8.1%) | 12,621 |
| `polymer_mw_da` | 0/13,728 (0.0%) | 0/13,728 (0.0%) | 13,728 |
| `crystallinity_pct` | 0/13,728 (0.0%) | 8,516/13,728 (62.0%) | 5,212 |
| `temperature_c` | 0/13,728 (0.0%) | 0/13,728 (0.0%) | 13,728 |
| `ph` | 12,364/13,728 (90.1%) | 12,775/13,728 (93.1%) | 953 |
| `log_time_h` | 12,536/13,728 (91.3%) | 12,932/13,728 (94.2%) | 796 |
| `buffer` | 0/13,728 (0.0%) | 411/13,728 (3.0%) | 13,317 |
| `substrate_form` | 13,311/13,728 (97.0%) | 13,722/13,728 (100.0%) | 6 |
| `seq_len` | 12,899/13,728 (94.0%) | 13,147/13,728 (95.8%) | 581 |
| `molecular_weight_da` | 0/13,728 (0.0%) | 13,147/13,728 (95.8%) | 581 |
| `gravy` | 0/13,728 (0.0%) | 13,147/13,728 (95.8%) | 581 |
| `isoelectric_point` | 0/13,728 (0.0%) | 13,147/13,728 (95.8%) | 581 |
| `net_charge_ph7` | 0/13,728 (0.0%) | 13,147/13,728 (95.8%) | 581 |
| `aromaticity` | 0/13,728 (0.0%) | 13,147/13,728 (95.8%) | 581 |
| `aliphatic_index` | 0/13,728 (0.0%) | 13,147/13,728 (95.8%) | 581 |

### ph

| Field | Before | After | Missing after |
|---|---:|---:|---:|
| `enzyme_sequence` | 20,138/23,426 (86.0%) | 20,138/23,426 (86.0%) | 3,288 |
| `sequence_embedding` | 17,335/23,426 (74.0%) | 19,189/23,426 (81.9%) | 4,237 |
| `polymer_class` | 0/23,426 (0.0%) | 22,676/23,426 (96.8%) | 750 |
| `polymer_kind` | 0/23,426 (0.0%) | 916/23,426 (3.9%) | 22,510 |
| `polymer_mw_da` | 0/23,426 (0.0%) | 0/23,426 (0.0%) | 23,426 |
| `crystallinity_pct` | 0/23,426 (0.0%) | 18,779/23,426 (80.2%) | 4,647 |
| `temperature_c` | 0/23,426 (0.0%) | 22,881/23,426 (97.7%) | 545 |
| `ph` | 0/23,426 (0.0%) | 0/23,426 (0.0%) | 23,426 |
| `log_time_h` | 22,452/23,426 (95.8%) | 22,452/23,426 (95.8%) | 974 |
| `buffer` | 19,452/23,426 (83.0%) | 19,452/23,426 (83.0%) | 3,974 |
| `substrate_form` | 23,294/23,426 (99.4%) | 23,294/23,426 (99.4%) | 132 |
| `seq_len` | 20,138/23,426 (86.0%) | 20,138/23,426 (86.0%) | 3,288 |
| `molecular_weight_da` | 0/23,426 (0.0%) | 20,138/23,426 (86.0%) | 3,288 |
| `gravy` | 0/23,426 (0.0%) | 20,138/23,426 (86.0%) | 3,288 |
| `isoelectric_point` | 0/23,426 (0.0%) | 20,138/23,426 (86.0%) | 3,288 |
| `net_charge_ph7` | 0/23,426 (0.0%) | 20,138/23,426 (86.0%) | 3,288 |
| `aromaticity` | 0/23,426 (0.0%) | 20,138/23,426 (86.0%) | 3,288 |
| `aliphatic_index` | 0/23,426 (0.0%) | 20,138/23,426 (86.0%) | 3,288 |

### degradation

| Field | Before | After | Missing after |
|---|---:|---:|---:|
| `enzyme_sequence` | 5,243/5,243 (100.0%) | 5,243/5,243 (100.0%) | 0 |
| `sequence_embedding` | 2,323/5,243 (44.3%) | 4,403/5,243 (84.0%) | 840 |
| `polymer_class` | 0/5,243 (0.0%) | 5,050/5,243 (96.3%) | 193 |
| `polymer_kind` | 0/5,243 (0.0%) | 844/5,243 (16.1%) | 4,399 |
| `polymer_mw_da` | 0/5,243 (0.0%) | 887/5,243 (16.9%) | 4,356 |
| `crystallinity_pct` | 0/5,243 (0.0%) | 3,331/5,243 (63.5%) | 1,912 |
| `temperature_c` | 0/5,243 (0.0%) | 5,090/5,243 (97.1%) | 153 |
| `ph` | 0/5,243 (0.0%) | 4,697/5,243 (89.6%) | 546 |
| `log_time_h` | 0/5,243 (0.0%) | 5,134/5,243 (97.9%) | 109 |
| `buffer` | 0/5,243 (0.0%) | 2,041/5,243 (38.9%) | 3,202 |
| `substrate_form` | 0/5,243 (0.0%) | 5,219/5,243 (99.5%) | 24 |
| `seq_len` | 0/5,243 (0.0%) | 5,243/5,243 (100.0%) | 0 |
| `molecular_weight_da` | 0/5,243 (0.0%) | 5,243/5,243 (100.0%) | 0 |
| `gravy` | 0/5,243 (0.0%) | 5,243/5,243 (100.0%) | 0 |
| `isoelectric_point` | 0/5,243 (0.0%) | 5,243/5,243 (100.0%) | 0 |
| `net_charge_ph7` | 0/5,243 (0.0%) | 5,243/5,243 (100.0%) | 0 |
| `aromaticity` | 0/5,243 (0.0%) | 5,243/5,243 (100.0%) | 0 |
| `aliphatic_index` | 0/5,243 (0.0%) | 5,243/5,243 (100.0%) | 0 |

## Label validation

| Task | Optima | Boundary (3+ series) | Pair endpoint | Interior | Unknown range | Missing value | Value range | Off-grid |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| temperature | 925 | 56 | 35 | 549 | 285 | 0 | 4.4–90.0 | 270 |
| ph | 1,983 | 838 | 17 | 762 | 366 | 0 | 2.5–11.0 | — |

Degradation labels are complete; boundary values are flagged but not altered.

| Endpoint | Records | Missing | Outside 0–100 | At 0 or 100 |
|---|---:|---:|---:|---:|
| `conversion_percent` | 1,310 | 0 | 0 | 648 |
| `depolymerization_percent` | 1,782 | 0 | 0 | 58 |
| `mass_loss_percent` | 2,151 | 0 | 0 | 88 |
| **all** | 5,243 | 0 | 0 | 794 |

Boundary optima are reported at the edge of a tested series with at least three values. A `pair_endpoint` optimum is at the edge of a range defined by only one comparison; it is flagged separately because the evidence is weaker. Neither flag changes the label. Temperature optima outside the 20–90 °C prediction grid are retained: the frozen evaluator scores grid predictions with a 5 °C tolerance and labels are never snapped to the grid. No label value changed between Data 2.0 and Data 2.1.

## Duplicates and conflicts

- **temperature**: 13,728 records retained; 38 flagged `candidate_duplicate_context`, 112 flagged `candidate_conflicting_*`.
- **ph**: 23,426 records retained; 0 flagged `candidate_duplicate_context`, 4 flagged `candidate_conflicting_*`.
- **degradation**: 5,243 records retained; 0 flagged `candidate_duplicate_context`, 0 flagged `candidate_conflicting_*`.

candidate duplicates and conflicts are flagged, not dropped: the available provenance cannot distinguish an independent replicate from a repeated extraction, so deleting records would remove valid task labels

- Candidate duplicate groups: 19 (38 records).
- Candidate conflict groups: 55 (116 records).
- Degradation possible-replicate groups: 211.
- pH readout direction disagreements: 908 groups (written to `database/readout_disagreements.jsonl`, retained).
- Experiments whose published pair weights sum above one: 1,532 (weights left unchanged).
- Label/pair conflicts recorded in `database/label_conflicts.jsonl`: 55 ({'optimum': 16, 'pair': 39}).
- Duplicate groups recorded in `database/label_duplicates.jsonl`: 19 (38 records).

### Why nothing was dropped

A first pass grouped labels by `experiment_uid` and found thousands of
apparent conflicts. Inspecting the sources showed that this identifier is
coarse: one PlasticDB interaction can carry several condition-level
experiments (for example the same interaction at 3.45% and 22.3%
crystallinity with different optima). Those are distinct experiments, not
duplicates. Grouping only records whose full available context agrees leaves
a small candidate set, and even there the provenance cannot distinguish an
independent replicate from a repeated extraction. Data 2.1 therefore keeps
every valid record and records the candidate groups explicitly instead of
silently deleting evidence. This preserves comparability with Data 2.0.

## Condition coverage and confounding

Data 2.0 labels carry no condition fields; the values below are recovered in
Data 2.1. Fractions are over the task's records, not over the records where
the condition applies. Fields that are constant within most papers are
context, not a causal signal, and are not automatically enabled in a model.

| Field | Records | Coverage | Papers | Papers with one value |
|---|---:|---:|---:|---:|
| `temperature.temperature_c` | 0 | 0.0% | 0 | - |
| `temperature.ph` | 12,775 | 93.1% | 334 | 288 (86%) |
| `temperature.time_h` | 12,932 | 94.2% | 321 | 232 (72%) |
| `temperature.buffer` | 411 | 3.0% | 12 | 10 (83%) |
| `temperature.substrate_form` | 13,722 | 100.0% | 392 | 312 (80%) |
| `temperature.crystallinity_pct` | 8,516 | 62.0% | 96 | 72 (75%) |
| `temperature.polymer_mw_da` | 0 | 0.0% | 0 | - |
| `ph.temperature_c` | 22,881 | 97.7% | 246 | 206 (84%) |
| `ph.ph` | 0 | 0.0% | 0 | - |
| `ph.time_h` | 22,452 | 95.8% | 215 | 191 (89%) |
| `ph.buffer` | 19,452 | 83.0% | 56 | 40 (71%) |
| `ph.substrate_form` | 23,294 | 99.4% | 299 | 264 (88%) |
| `ph.crystallinity_pct` | 18,779 | 80.2% | 45 | 36 (80%) |
| `ph.polymer_mw_da` | 0 | 0.0% | 0 | - |
| `degradation.temperature_c` | 5,090 | 97.1% | 226 | 162 (72%) |
| `degradation.ph` | 4,697 | 89.6% | 206 | 179 (87%) |
| `degradation.time_h` | 5,138 | 98.0% | 237 | 139 (59%) |
| `degradation.buffer` | 2,041 | 38.9% | 49 | 40 (82%) |
| `degradation.substrate_form` | 5,219 | 99.5% | 239 | 187 (78%) |
| `degradation.crystallinity_pct` | 3,331 | 63.5% | 100 | 56 (56%) |
| `degradation.polymer_mw_da` | 887 | 16.9% | 75 | 51 (68%) |

## Evidence-only review

- 594 papers have evidence but no task label; 594 carry evidence records, 533 of them without a DOI.
- pH activity rows in those papers: 10,135; pH experiments with at least three values: 0; papers with such a series: 0.
- Papers with a temperature series of at least three values: 0.
- evidence-only papers carry single-condition measurements; none contains a pH or temperature series with at least three values, so no additional optimum or pairwise label can be derived from the evidence layer.

## Unresolved issues

- `papers_without_doi`: 533
- `papers_without_doi_scope`: 533 evidence-only PAzY pH/activity papers (paper_0003-paper_1665) have no DOI in any available source; they remain evidence-only and no label was invented for them
- `unmapped_polymer_labels`: {'other': 1}
- `temperature_records_without_sequence`: 581
- `ph_records_without_sequence`: 3288
- `degradation_records_without_embedding`: 840
- `conversion_paper_dependence`: conversion is dominated by paper_0205; see endpoints_after
- `plasticdb_conditions`: recovered from the hash-verified 2026.48 CSV release
- `temperature_ph_polymer_mw`: molecular weight is not recoverable for the temperature and pH views because the Data 2.0 master does not carry an observation-level PlasticDB key
- `polymer_kind`: kind is present only when PlasticDB supplies it or the polymer label contains an explicit blend/copolymer/oligomer suffix; missing kind is not guessed
- `off_grid_temperature_optima`: reported optima outside 20-90 C are retained; predictions are still scored on the frozen grid with a 5 C tolerance
- `condition_fields_below_50pct`: {'temperature.buffer': 0.0299, 'degradation.buffer': 0.3893, 'degradation.polymer_mw_da': 0.1692}
- `candidate_conflicts_retained`: 116

## Split

- 554 benchmark papers, anchored on `v0.0.1`; 0 new, 0 removed.

## Interpretation

- Missing values stay `null`; no condition or feature was zero-filled.
- Conditions are recovered metadata and optional context features. They are not
  silently enabled in the legacy model contract.
- Candidate duplicates and conflicts are flagged and reported; every valid task
  record is retained because the available provenance cannot prove a repeat.
- Pair weights are the published Data 2.0 weights; anomalies are reported, not
  rewritten.
