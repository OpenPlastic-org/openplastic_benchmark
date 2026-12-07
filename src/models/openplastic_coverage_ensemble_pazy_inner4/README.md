# OpenPlastic-CoverageEnsemble-PAZy-Inner4 (config D = B + C)

Combines both study arms: 4-fold inner policy CV (config B) **and** the PAZy
supervision below (config C).

Config C of the PAZy integration study: the **unchanged** OpenPlastic-CoverageEnsemble-v1.0.1
algorithm (12-kind candidate pool, greedy forward selection + coordinate ascent on
mixture weights inside `train()`, seed 1729) fed with additional supervision derived
from the dataset's own supplementary PAZY assays.

## Where the extra supervision comes from

Derived only from `dataset/v1.0.1/pazy_assays.jsonl` (no benchmark labels are read):

- **Series optima** — for a PAZY protein assayed at ≥ 3 distinct temperatures within one
  paper and one (metric_type, unit), the temperature of the highest reported activity
  becomes a pseudo-optimum label row (weight 0.2 × the source row's weight) attached to
  benchmark training rows of the same paper. This mirrors the benchmark's own `B_sweep`
  labelling. Supply: 15 series optima across 1,489 assays.
- **Series preferences** — for ≥ 2 distinct temperatures, higher-activity-beats-lower
  enters the ordinal kinds' midpoint supervision as one synthetic "experiment" per
  protein series, so the per-experiment normalization caps each protein's total
  pairwise influence at the same level as a benchmark comparison. Supply: 213 pairs.

Assay temperatures are **never** interpreted as optima (only multi-temperature series
produce labels).

## Leakage controls

- A PAZY item is usable in a fit only when its `doi_normalized` matches the DOI of a row
  of the **current training partition** — filtered once at the outer `train()` scope and
  re-filtered for every inner policy fold, so held-out papers' PAZY records are excluded
  without the model ever seeing the fold structure.
- Attachment is **paper-level and cross-family by construction**: the dataset publisher's
  overlap policy already archived all 6,251 PAZY assays sharing (DOI, polymer family)
  with OpenPlastic, and 0 cross-source duplicates were confirmed. PAZY records carry no
  enzyme sequences and no organism, so no enzyme-level join exists.
- Official splits, grid, tolerance, macro groups, score weights and limits are untouched.

## Results

See `src/research/pazy_integration/` for the controlled A/B/C/D comparison. Inner-CV
harness (15 outer folds, paper-grouped): the PAZy kinds scored at or below their
no-PAZy controls (e.g. `pazy_ord_both` 57.52 vs `ordinal` 57.65; `know_pazy_both` 58.32
vs `know_ord_tail` 58.41) — the paper-level cross-family join carries no usable signal
at this supply size (mean 3.2 optima / 20.8 pairs eligible per fold).
