# Changelog

## Dataset names (Data 1.0 – Data 2.1)

Datasets are now named chronologically, independent of benchmark release labels:

- `Data 1.0` – temperature `v1.0`
- `Data 1.1` – temperature `v1.0.1-prepazy` (dataset_version `v1.0.1`)
- `Data 1.2` – temperature `v1.0.1`
- `Data 1.3` – temperature `v0.0.1`
- `Data 1.4` – optimal pH `v0.1.0`
- `Data 1.5` – optimal pH `v0.2.0`
- `Data 1.6` – degradation `v0.1.0`
- `Data 2.0` – unified master `v0.0.1` (`data/master/v0.0.1`)
- `Data 2.1` – additive unified audit `v0.1.0` (`data/master/v0.1.0`), not scored

Data 2.1 keeps the Data 2.0 labels, pair weights and shared split and adds recovered
conditions, standardised identities, field-level provenance and sequence features. Its
audit is in `data/master/v0.1.0/reports/data_2_1_audit.md`; no leaderboard has been
rebuilt on it. The full 419 MB tree is published as `data-2.1-v0.1.0.tar.gz` on the
[`data-2.1` release](https://github.com/OpenPlastic-org/openplastic_benchmark/releases/tag/data-2.1);
`scripts/fetch_data_2_1.py` downloads, verifies and extracts it. Only the manifest,
audit reports, feature schemas and shared split are committed.

The labels are presentation names. Original versions, paths, aliases and file SHAs stay
unchanged and are catalogued in `releases.json` together with the note needed to tell
apart datasets that share an old version number (Data 1.1/1.2 and Data 1.3/Data 2.0).
The release `v0.0.6` provenance now points at Data 1.4, the dataset its result files
actually scored, even though its results directory is named `results/ph/v0.2.0`.

## Benchmark releases (v0.0.1 – v0.0.14)

Benchmark releases are now numbered chronologically and catalogued in
[`releases.json`](releases.json). The repository `VERSION` file stays `v0.0.1` (the
repository layout version); the benchmark release labels are separate.

- `v0.0.1` – temperature `v1.0` (`results/v1.0`)
- `v0.0.2` – temperature `v1.0.1-prepazy` (`results/v1.0.1-prepazy`)
- `v0.0.3` – temperature `v1.0.1` (`results/v1.0.1`)
- `v0.0.4` – temperature `v0.0.1` (`results/v0.0.1`)
- `v0.0.5` – optimal pH `v0.1.0` (`results/ph/v0.1.0`)
- `v0.0.6` – optimal pH `v0.2.0` (`results/ph/v0.2.0`)
- `v0.0.7` – optimal pH `v0.3.0` (`results/ph/v0.3.0`)
- `v0.0.8` – optimal pH `v0.4.0` (`results/ph/v0.4.0`)
- `v0.0.9` – optimal pH `v0.5.0` (`results/ph/v0.5.0`)
- `v0.0.10` – degradation `v0.1.0` (`results/biodegradation/v0.1.0`)
- `v0.0.11` – temperature + optimal pH + degradation on the unified master dataset
  `v0.0.1` (`results/v0.0.11`, `results/ph/v0.0.11`,
  `results/biodegradation/v0.0.11`)
- `v0.0.12` – endpoint-aware degradation index on the same Data 2.0 master
  (`results/biodegradation/v0.2.0`)
- `v0.0.13` – adds the identity-only **Enzyme Prior** to all three tasks and
  re-evaluates six models per task on the unchanged Data 2.0 master, shared split
  and protocols (`results/v0.0.13`, `results/ph/v0.0.13`,
  `results/biodegradation/v0.0.13`). An unseen enzyme falls back to the global
  training prior, never to a polymer group.
- `v0.0.14` – simplifies every active board to **Enzyme Prior**, **Ridge Regression**
  and **LightGBM**, re-evaluated on the unchanged Data 2.0 master, shared split and
  protocols (`results/v0.0.14`, `results/ph/v0.0.14`,
  `results/biodegradation/v0.0.14`). Polymer Prior, Enzyme–Polymer Lookup, the
  sequence–polymer / coverage ensembles and LightAttention are removed from the active
  boards but remain implemented and preserved in every historical result. A new
  canonical `ridge_regression` submission provides the linear model for all three
  tasks, including a pure per-endpoint degradation Ridge. No label, split, grid,
  tolerance, weight or metric changed. Feature-contribution and prediction-error
  audits are under `analysis/v0.0.14/`.

The unified results were re-homed from the colliding `results/v0.0.1` path to
`results/v0.0.11` (temperature), `results/ph/v0.0.11` (pH) and
`results/biodegradation/v0.0.11` (degradation). Historical results, files and SHAs are
unchanged; the evaluators refuse to overwrite an existing result without `--overwrite`.
The website exposes the release selector and keeps every original version name working
through the `?dataset=` alias.

## v0.0.1

- Reorganised the repository into `data/`, `src/`, `configs/`, `runs/`, `scripts/`, website files and `tests/`, keeping compatibility links for old paths.
- Added immutable, timestamped run tracking with `runs/registry.json` and `runs/latest.json`.
- Imported published temperature, pH and biodegradation results as read-only legacy metadata under `runs/legacy/`.
- Added the unified `data/master/v0.0.1` dataset with temperature, pH and degradation views, a shared paper-level split, and preserved missing labels/provenance.
- Added unified biodegradation evaluation under `results/biodegradation/v0.0.11/`: mass loss, depolymerization and conversion are fitted and scored separately. The Data 2.0 leaderboard also reports a declared weighted summary — 45% mass loss + 45% depolymerization + 10% conversion, each component being the endpoint's `100 − MAE` score — while retaining every endpoint metric. Raw labels are never pooled, and the archived Data 1.6 board keeps its endpoint-only schema.
- The website now shows the selected release's leaderboard directly, including all five temperature models, all five optimal-pH models and the three degradation models, each with a clickable inline description; archived releases remain available through the release selector.
- Historical datasets, results, protocols and website URLs are unchanged.
