# Dataset v1.0.1

v1.0.1 is the PlasticDB-derived benchmark corpus extended with validated PAZY activity-series labels. It supersedes the pre-PAZy v1.0.1 release, which is archived unchanged at [`v1.0.1-prepazy`](../v1.0.1-prepazy/README.md) together with its published results. Scoring protocol remains v1.0. Historical v1.0 data and results are unchanged.

| File | Records | Use |
|---|---:|---|
| optimal_temperature.jsonl | 903 | Scored optimum labels (899 inherited + 4 PAZY series optima) |
| temperature_pairs.jsonl | 12,444 | Scored temperature preferences (12,418 inherited + 26 PAZY series comparisons) |
| pazy_assays.jsonl | 1,489 | Supplementary assays, unchanged from the archived release |
| combined.jsonl | 14,836 | Typed union incl. provenance for every derived label |

## What was added and why it is valid

From the 1,489 supplementary PAZY assays, only multi-temperature activity series
(same protein, paper, metric_type and unit) can produce labels — a single assay
temperature is never interpreted as an optimum:

- **4 series optima** (`label_source` `C_pazy_series`): activity peaks of series with
  >= 3 distinct temperatures, attached to benchmark papers `paper_0289`, `paper_0405`,
  `paper_0570`, `paper_1417` (peaks 65, 50, 30, 30 degC). This mirrors the benchmark's
  own `B_sweep` labelling.
- **26 series comparisons**: higher-activity-beats-lower pairs from series with
  >= 2 temperatures on benchmark papers, `comparison_weight = 1/n` per series exactly
  like the published comparisons' per-experiment normalization.

The remaining PAZY assays (including 11 further series optima and 187 comparisons in
papers outside the benchmark corpus) stay supplementary in `pazy_assays.jsonl` and
carry full provenance in `combined.jsonl`. Extraction is reproducible:
`python tools/extract_pazy_labels.py --fill-polymer`, then
`python tools/build_v1_1.py`.

## Splits and comparability

The scored-optimum paper set is unchanged (the 4 new optima attach to existing
papers), so `splits/v1.0.1/cross_paper.json` is byte-identical to the archived
release's assignment (387 papers, 3 repeats x 5 folds, `base_seed=0`). Cross-release
differences in OpenPlastic Score therefore reflect training data only; the 4 new
scored rows change the evaluation set by 0.4%. `pairwise_accuracy` gains the 26 new
test-side pairs.

## Leakage statement

PAZY records carry no enzyme sequences and no organism; identity overlap with
OpenPlastic enzymes cannot be established, and the publisher's overlap policy already
archived all 6,251 assays sharing (DOI, polymer family) with OpenPlastic. The 30
derived labels attach paper-level, cross-family evidence only. PAZY's supplied export
has no licence declaration; the OpenPlastic licence is not applied to PAZY.

Regenerate this release in a fresh checkout with `python tools/build_v1_0_1_pazy.py`, then
`python tools/make_splits.py --version v1.0.1`. The builder refuses to overwrite an
existing release.
