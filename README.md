# OpenPlastic Benchmark

An open benchmark for recommending **which temperatures to try** when degrading a
plastic with an enzyme or a microorganism.

Given an enzyme, a polymer and the known assay conditions, a model returns **three
temperatures** ordered by priority. It scores well when one of those three is the
temperature the original study reported as best. Three recommendations, because a lab
can usually afford a few trials — and because, on this data, one is demonstrably not
enough. The same benchmark also scores **optimal pH** and **biodegradation percentage**
as separate tasks with their own boards and scoring.

Everything is public: the data, the splits, the evaluator, the submitted models and the
results. No server, no database, no paid infrastructure — GitHub repositories, Actions
and Pages only.

## Current release (v0.0.14)

The current release simplifies every board to the same three-model comparison:

- **Enzyme Prior** — identity-only reference (`enzyme_id`, or the SHA-256 of a confirmed
  sequence). It learns what the training fold reported for that enzyme and falls back to
  the global training prior for an unseen enzyme; it never falls back to a polymer group.
- **Ridge Regression** — a transparent L2-regularised linear model over the task's
  model-facing features, with all preprocessing fitted inside the training fold.
- **LightGBM** — the gradient-boosted point regressor: temperature with residual
  calibration, one continuous optimal-pH value, and one regressor per degradation endpoint.

Polymer Prior, Enzyme–Polymer Lookup, the sequence–polymer ensembles, the coverage
ensemble and LightAttention are no longer on the active boards. They remain implemented,
documented and preserved in every historical result directory.

Every task is re-evaluated on the unchanged **Data 2.0** master dataset (`v0.0.1`), the
same shared 3 × 5 cross-paper split, and the same protocols (`v1.0`, `ph_v0.5`,
`biodegradation_v0.2`). No label, split, grid, tolerance, weight or metric changed. The
`v0.0.13` boards and every earlier release, dataset and result directory remain preserved
under their original immutable paths.

Machine-readable: temperature at
[`results/v0.0.14/leaderboard.json`](results/v0.0.14/leaderboard.json), pH at
[`results/ph/v0.0.14/leaderboard.json`](results/ph/v0.0.14/leaderboard.json), and
degradation at
[`results/biodegradation/v0.0.14/leaderboard.json`](results/biodegradation/v0.0.14/leaderboard.json)
(with `leaderboard.csv` beside each). The previous boards remain archived, including the
endpoint-aware `v0.0.12`/`v0.2.0` degradation board and the endpoint-only
[`results/biodegradation/v0.0.11/leaderboard.json`](results/biodegradation/v0.0.11/leaderboard.json),
the Data 1.6 degradation board at
[`results/biodegradation/v0.1.0/leaderboard.json`](results/biodegradation/v0.1.0/leaderboard.json),
and the earlier `v1.0.1` temperature board at
[`results/v1.0.1/leaderboard.json`](results/v1.0.1/leaderboard.json).

Read the two learned models as a contrast rather than a single ranking. They see the same
fold and the same model-facing inputs, so the difference between them is what needs tree
interactions rather than a linear effect. The gap to Enzyme Prior is the value of enzyme
identity alone; the macro columns show where the two learned models trade accuracy on the
40–60 °C core for the colder and hotter tails.

The release also ships a generated three-model audit:

- [`analysis/v0.0.14/feature_contributions.md`](analysis/v0.0.14/feature_contributions.md)
  groups each model's native attribution (absolute standardised Ridge coefficients or
  LightGBM gain) by input family, so the models are comparable without pretending the
  numbers are causal.
- [`analysis/v0.0.14/prediction_errors.md`](analysis/v0.0.14/prediction_errors.md)
  breaks out-of-fold error down by label range, polymer and seen versus unseen enzyme
  identity.
- The machine-readable JSON files and the script that produces them
  (`scripts/analyze_three_model_benchmark.py`) sit beside those reports.

## Releases

Benchmark releases are numbered chronologically (`v0.0.1`, `v0.0.2`, ...). The label is
stable; result directories are never renamed, so historical files, SHAs and
`source_result` references stay valid. Original version names remain accepted as aliases
on the website (`?dataset=<original-version>`) and in documentation. The machine-readable
catalog is [`releases.json`](releases.json); the table below is generated from it.

| Release | First evaluated | Task | Results directory | Dataset | Protocol | Original version |
| --- | --- | --- | --- | --- | --- | --- |
| `v0.0.1` | 2026-11-30 | temperature | `results/v1.0` | Data 1.0 | `v1.0` | `v1.0` |
| `v0.0.2` | 2026-11-30 | temperature | `results/v1.0.1-prepazy` | Data 1.1 | `v1.0` | `v1.0.1-prepazy` |
| `v0.0.3` | 2026-12-01 | temperature | `results/v1.0.1` | Data 1.2 | `v1.0` | `v1.0.1` |
| `v0.0.4` | 2026-12-01 | temperature | `results/v0.0.1` | Data 1.3 | `v1.0` | `v0.0.1` |
| `v0.0.5` | 2026-12-02 | optimal pH | `results/ph/v0.1.0` | Data 1.4 | `ph_v0.2` | `v0.1.0` |
| `v0.0.6` | 2026-12-02 | optimal pH | `results/ph/v0.2.0` | Data 1.4 | `ph_v0.3` | `v0.1.0` |
| `v0.0.7` | 2026-12-02 | optimal pH | `results/ph/v0.3.0` | Data 1.5 | `ph_v0.4` | `v0.3.0` |
| `v0.0.8` | 2026-12-03 | optimal pH | `results/ph/v0.4.0` | Data 1.5 | `ph_v0.5` | `v0.4.0` |
| `v0.0.9` | 2026-12-04 | optimal pH | `results/ph/v0.5.0` | Data 1.5 | `ph_v0.5` | `v0.5.0` |
| `v0.0.10` | 2026-12-04 | degradation | `results/biodegradation/v0.1.0` | Data 1.6 | `biodegradation_v0.1` | `v0.1.0` |
| `v0.0.11` | 2026-12-08 | temperature + optimal pH + degradation | `results/v0.0.11`, `results/ph/v0.0.11`, `results/biodegradation/v0.0.11` | Data 2.0 | `v1.0`, `ph_v0.5`, `biodegradation_v0.1` | `v0.0.1` (master) |
| `v0.0.12` | 2026-12-08 | degradation | `results/biodegradation/v0.2.0` | Data 2.0 | `biodegradation_v0.2` | `v0.0.1` (master) |
| `v0.0.13` | 2026-12-09 | temperature + optimal pH + degradation | `results/v0.0.13`, `results/ph/v0.0.13`, `results/biodegradation/v0.0.13` | Data 2.0 | `v1.0`, `ph_v0.5`, `biodegradation_v0.2` | `v0.0.1` (master) |
| `v0.0.14` | 2026-12-10 | temperature + optimal pH + degradation | `results/v0.0.14`, `results/ph/v0.0.14`, `results/biodegradation/v0.0.14` | Data 2.0 | `v1.0`, `ph_v0.5`, `biodegradation_v0.2` | `v0.0.1` (master) |

Each release records its dataset name, dataset version, evaluation protocol and major
changes in [`releases.json`](releases.json). A release that changes labels, splits,
scores or model inputs gets a new dataset version; a release that only re-evaluates or
reorganises gets a new release label. Published result directories are frozen in place.
`latest` in the catalog points every task at the most recent release that evaluated it,
so a single-task release does not relabel another task's unchanged board.

One historical path is deliberately confusing: `results/ph/v0.2.0` was evaluated on
**Data 1.4** (dataset `v0.1.0`), and its result files record that dataset SHA. **Data 1.5**
first appears in `results/ph/v0.3.0`. The release catalog and the `datasets` array state
this explicitly; neither result directory is renamed.

### Dataset names

Datasets are numbered chronologically, independent of benchmark release labels. The
currently scored unified master is **Data 2.0**; **Data 2.1** is the additive,
quality-corrected successor and is not scored until models are retrained. Everything
before Data 2.0 is **Data 1.0**–**Data 1.6**.
These names are presentation labels, not replacement ids: the original dataset version,
path and file SHA remain the immutable identifiers. Two datasets can share an old version
number (`Data 1.1` and `Data 1.2` are both `v1.0.1`; `Data 1.3` and `Data 2.0` are both
`v0.0.1`), so use the path, the data label or a task-prefixed alias.

| Dataset | Original version | Task | Path | First release | Note |
| --- | --- | --- | --- | --- | --- |
| Data 1.0 | `v1.0` | temperature | `data/dataset/v1.0` | `v0.0.1` | Original PlasticDB corpus; no PAZY labels. |
| Data 1.1 | `v1.0.1` (`v1.0.1-prepazy`) | temperature | `data/dataset/v1.0.1-prepazy` | `v0.0.2` | Pre-PAZy snapshot: 899 optima, 12,418 comparisons. |
| Data 1.2 | `v1.0.1` | temperature | `data/dataset/v1.0.1` | `v0.0.3` | Adds 4 PAZY optima and 26 comparisons to Data 1.1. |
| Data 1.3 | `v0.0.1` | temperature | `data/dataset/v0.0.1` | `v0.0.4` | PAZY-v2-expanded historical temperature corpus. |
| Data 1.4 | `v0.1.0` | optimal pH | `data/dataset/ph/v0.1.0` | `v0.0.5` | pH trial corpus; also scored by release `v0.0.6`. |
| Data 1.5 | `v0.2.0` | optimal pH | `data/dataset/ph/v0.2.0` | `v0.0.7` | Complete-source pH corpus: 1,983 optima, 21,443 comparisons. |
| Data 1.6 | `v0.1.0` | degradation | `data/dataset/biodegradation/v0.1.0` | `v0.0.10` | Per-endpoint degradation measurements. |
| Data 2.0 | `v0.0.1` (master) | unified | `data/master/v0.0.1` | `v0.0.11` | One paper/experiment/label database and one shared split. |
| Data 2.1 | `v0.1.0` (master) | unified | `data/master/v0.1.0` | not released | Additive quality audit and feature enrichment; same labels and split, no scores yet. Full tree is a [release asset](https://github.com/OpenPlastic-org/openplastic_benchmark/releases/tag/data-2.1). |

The machine-readable catalog of published datasets, including every alias, provenance
pointer and file SHA, is the `datasets` array in [`releases.json`](releases.json).

### Canonical model roster

The temperature board is standardized on three canonical models. Directory names, result
files and run IDs stay stable; the display names are presentation only.

| Canonical ID | Display name |
| --- | --- |
| `enzyme_prior` | Enzyme Prior |
| `ridge_regression` | Ridge Regression |
| `openplastic_reg_kernel` | LightGBM |

`Enzyme Prior` is the identity-only reference: it reads no polymer or sequence features,
and an enzyme unseen in the training fold uses the global fold prior. Its README documents
that fallback explicitly. Polymer Prior, Enzyme–Polymer Lookup and the sequence–polymer /
coverage ensembles remain implemented and preserved in the run history and in every
published result, but are excluded from the active board. Display names, aliases and one
reusable description per model live in [`model_catalog.json`](model_catalog.json); the
temperature, pH and biodegradation pages all read that file, so a description is never
duplicated in HTML. The same catalog also drives the per-model metadata in each
`src/models/<id>/metadata.json`.

The unified master dataset `v0.0.1` projects temperature, pH and degradation labels from
the same papers onto one paper-level split. `scripts/evaluate_unified.py` applies the
frozen temperature protocol to that shared split, verifies that the test ids are
identical across models, and writes the usual `results/v0.0.14/models/<id>.json` input for
the leaderboard builder. It never rebuilds data or changes a dataset version:

```bash
.venv/bin/python scripts/evaluate_unified.py --model active
.venv/bin/python scripts/evaluate_unified.py --model seqpoly_duo --limit-folds 1 \
    --no-track --out /tmp/seqpoly_duo_smoke.json
```

A `--limit-folds` run is partial, is written under `results/v0.0.14/smoke/` by default,
and is never publishable. Existing result files are never overwritten without an
explicit `--overwrite`.

## Second task: optimal pH (trial)

The same machinery now also scores a second question: **which pH to try**. Given the
same kind of record, a model returns **one continuous optimal-pH value** — no rounding,
no prediction grid; the evaluator scores it exactly as returned. Labels come from two
sources, each contributing only what it can support: PlasticDB's reported optima
(`A_reported`) and PAZY activity-vs-pH sweeps reduced to the unique maximum of one
condition-matched experiment (`C_pazy_series`; a single assay pH is never interpreted as
an optimum).

The task keeps its own protocol and scoring (`configs/ph_config.yaml`,
`benchmark/ph_evaluate.py`), its own leaderboard builder
(`scripts/make_ph_leaderboard.py`) and its own results tree (`results/ph/`). The unified
board evaluates the master pH views on the shared paper-level split, so its folds line up
with the temperature and degradation tasks; the older pH-only dataset and split results
remain archived. No temperature file, split, score or workflow default is modified. On
the site, switch tasks with the pills next to the logo (`?task=ph`, `?task=biodegradation`).
Results are versioned independently of the dataset (as with temperature): the current
unified board is `results/ph/v0.0.14/` — the master pH views on the shared 3 × 5
cross-paper split, scored with protocol `ph_v0.5` and buffer-free inputs. The published
buffer-free `results/ph/v0.5.0/` board, the earlier `results/ph/v0.4.0/` board and the
ph_v0.4 (`results/ph/v0.3.0/`), ph_v0.3 (`results/ph/v0.2.0/`) and ph_v0.2
(`results/ph/v0.1.0/`) results are frozen archives (each still verified under its own
protocol).

The unified pH board is standardized on the same three canonical models as temperature.
Directory names, result files and run IDs stay stable; display names are presentation
only.

| Canonical ID | Display name |
| --- | --- |
| `enzyme_prior` | Enzyme Prior |
| `ridge_regression` | Ridge Regression |
| `ph_reg_kernel` | LightGBM |

Polymer Median Prior, Enzyme–Polymer Lookup, `ph_seqpoly_duo` and `ph_rlat` remain
implemented and preserved in the run history and in every published result, but are
excluded from the active board. `scripts/evaluate_unified_ph.py` applies the frozen pH
protocol to the shared split, verifies that every model sees the same held-out ids, and
writes the `results/ph/v0.0.14/models/<id>.json` inputs for
`scripts/make_ph_leaderboard.py`:

```bash
.venv/bin/python scripts/evaluate_unified_ph.py --model active
.venv/bin/python scripts/evaluate_unified_ph.py --model ph_rlat --limit-folds 1 \
    --out /tmp/ph_rlat_smoke.json
.venv/bin/python scripts/make_ph_leaderboard.py --version v0.0.14
```

A `--limit-folds` run is partial, is written under `results/ph/v0.0.14/smoke/` by default,
and is never publishable. Existing result files are never overwritten without an
explicit `--overwrite`.

The model-facing [pH feature schema](configs/ph_feature_schema.json) excludes all
buffer information: raw text, type, composition, concentration and buffer-derived
pH. Both optimal-label and pairwise training inputs, plus prediction inputs, pass
through the same allowlist. Stored datasets, experimental labels, paper splits and
scoring are unchanged. The active unified board retrains the three canonical models on all
15 folds; the other configurations stay archived. Previous results remain archived.

Trial status (protocol `ph_v0.5`, dataset master `v0.0.1`, whose pH views equal
`ph v0.2.0`): 1,983 optima over 265 papers (469 PlasticDB reported + 1,149 from
PlasticDB condition-matched pH series + 365 PAZY sweep-derived; 21,443 within-setting
comparisons as a secondary file; 47,979 auxiliary activity-at-pH records that are never
labels). Two statistical baselines (polymer-only and enzyme–polymer lookup) anchor the
board.

The score is **measured-activity retention, paper-balanced** (validation evidence and
audits: [`research/ph_benchmark/PHASE12_ACTIVITY_PROTOCOL_STUDY.md`](
research/ph_benchmark/PHASE12_ACTIVITY_PROTOCOL_STUDY.md)):

- **Score = 100 × mean over the 95 scoreable papers of each paper's mean retention.**
  A record is *scoreable* when its own experiment has a measured activity-vs-pH curve
  (≥2 points, positive peak): all 1,149 PlasticDB-series + all 365 PAZY optima qualify
  (1,514 of 1,983 records; the 469 reported-only optima have no measured series anywhere
  and are never scored). The prediction is snapped to the nearest **measured** pH of that
  record's own curve — ties to the lower pH, never interpolated — and scored as
  `A(snapped)/max(A)`. A model that always names the measured peak scores 100; a constant
  pH 8.0 retains about 76% (paper-macro). Retention grades boundary maxima by the
  measured dose-response instead of punishing a near-miss past a sweep edge. MAE, RMSE
  (with balanced pH groups), R², Pearson and Spearman are computed on all 1,983 records
  and reported as diagnostics only. Each paper weighs equally: three papers hold 87% of
  the scoreable records (one alone 47%), which a record-weighted mean would reduce to a
  three-paper benchmark.
- **The polymer-only baseline is the leaderboard's reference.** Every model is listed
  with its lift (score minus the baseline's, on the same folds) and *headroom
  captured* — that lift as a share of what remains above the baseline, where 100%
  would mean a perfect model — plus per-group MAE deltas in each model's detail view.

Protocol and data provenance, including the PAZY licensing caveat:
[`research/ph_benchmark/PHASE3_PROTOCOL.md`](research/ph_benchmark/PHASE3_PROTOCOL.md)
and [`dataset/ph/v0.2.0/dataset_card.md`](dataset/ph/v0.2.0/dataset_card.md).

## What the target is, and is not

The target is **the best temperature the original study reported** — a stated optimum,
or the peak of a temperature sweep. It is not the true physical optimum.

This matters for interpreting any score here:

- 93% of the reported optima land on a multiple of 5 °C. They are grid choices.
- Only 9% of published sweeps bracket a peak, testing both a lower and a higher
  temperature.
- So the labels carry roughly **±5 °C of irreducible noise**, and a model cannot be
  shown to resolve anything finer.

A model that tops this leaderboard predicts what experienced researchers chose and
found to work. That is a useful thing to predict. It is not a measurement.

## Quick start

```bash
git clone https://github.com/OpenPlastic-org/openplastic_benchmark.git
cd openplastic_benchmark
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest tests/ -q
```

A virtual environment is worth the extra line: the system Python on macOS and most
Linux distributions has none of these packages, and `python -m benchmark.evaluate` will
fail with `ModuleNotFoundError: No module named 'yaml'`.

```bash
.venv/bin/python -m benchmark.evaluate --model submissions/baseline_plastic_only
```

Build your own by copying
[`submissions/baseline_plastic_only/`](submissions/baseline_plastic_only/) — a complete
working submission, not an empty skeleton — and changing two functions:

```python
def train(optimal_data, pairwise_data):
    """Fit on this fold's training records; return whatever predict() needs."""

def predict(model, sample):
    """Return exactly three distinct temperatures from the grid, best first."""
```

See [CONTRIBUTING.md](CONTRIBUTING.md) to submit.

## The data

The section below describes **Data 1.2** (the original `v1.0.1` temperature corpus).
**Data 2.0** (`data/master/v0.0.1`) carries the same temperature labels forward, adds
the pH and degradation views, and evaluates all tasks on one shared paper-level split.
Original versions and paths remain available as immutable archives.

**Data 2.1** (`data/master/v0.1.0`) is the additive, quality-corrected successor to
Data 2.0. It keeps the same 42,397 labels, paper-disjoint split and published pair
weights, and adds recovered PlasticDB/PAzY conditions, standardised polymer and enzyme
identities, field-level provenance, sequence features and exact-sequence embeddings.
Duplicate, conflicting and boundary labels are flagged in the database rather than
deleted. No model has been retrained on it, so every leaderboard below still reports
Data 2.0. See the [Data 2.1 README](data/master/v0.1.0/README.md) and
[data audit](data/master/v0.1.0/reports/data_2_1_audit.md).

The uncompressed tree is ~419 MB, so it is published as a compressed release asset
rather than Git history. Restore it with
`.venv/bin/python scripts/fetch_data_2_1.py`; the manifest, audit reports, feature
schemas and shared split remain in the repository.

v1.0.1 adds **1,489 supplementary PAZY assays** and removes nine exact duplicate
OpenPlastic comparisons. The [combined evidence file](dataset/v1.0.1/combined.jsonl)
contains **14,806 records**. PAZY assays are excluded from benchmark training and
scoring because their assay temperatures are not validated optimum or preference
labels. **6,251 PAZY overlap records** were archived using shared DOI and polymer
family, as documented in the [data audit](dataset/pazy_openplastic_candidate/README.md).
See the [v1.0.1 release notes](dataset/v1.0.1/README.md) for provenance and downloads.


| File | Records | Papers | One record is |
|---|---:|---:|---|
| [`optimal_temperature.jsonl`](dataset/v1.0.1/) | 899 | 300 | a reported best temperature for one setting |
| [`temperature_pairs.jsonl`](dataset/v1.0.1/) | 12,418 | 240 | "at this setting, T1 beat T2" |

Derived from [PlasticDB](https://v2.plasticdb.org) release 2026.48 (CC BY 4.0). Every
record is a real published experiment. Missing values are `null` and are never filled
with zero. Sequence embeddings ship separately in
[`features/enzyme_embeddings.parquet`](features/), keyed by `enzyme_id`.

[`dataset/v1.0.1/feature_schema.json`](dataset/v1.0.1/feature_schema.json) documents every
field: type, unit, provenance, completeness, and whether it is known before an
experiment runs.

Two things about the pairwise file:

- A comparison is **not** an optimum. A sweep over five temperatures yields ten
  comparisons from one experiment: 12,418 comparisons come from 1,588 experiments.
- 79% of the sweeps behind them tested only two temperatures. Such a pair is decent
  evidence of a preference and poor evidence of an optimum.

## Evaluation

Three repeated splits × five folds = **15 train/test evaluations**, grouped by
`paper_id`. The splits are fixed in
[`splits/v1.0.1/cross_paper.json`](splits/v1.0.1/cross_paper.json) and identical for every
model.

**Both datasets are split jointly.** 153 of the 387 papers contribute to both files. If
they were split independently, a paper's pairwise comparisons could sit in training
while the optimum those same comparisons produced sat in the test fold. The evaluator
asserts this on every fold rather than assuming it.

A recommendation is correct when it is **within 5 °C** of the target — half the grid
spacing, so the right candidate was named.

Out-of-fold predictions are pooled within each repeat, metrics are computed on the
pooled predictions, and the three repeats are averaged. Repeats re-split the same
papers, so the reported spread describes sensitivity to the split, not a confidence
interval on new data.

### The OpenPlastic Score

```python
score = 100 * (0.30*micro_top1 + 0.15*micro_top2 + 0.15*micro_top3
             + 0.20*macro_top1 + 0.10*macro_top2 + 0.10*macro_top3)
```

60% on the natural distribution, 40% on balance across temperature groups, and 50% in
total on getting it right with a single experiment. MAE, runtime and pairwise accuracy
are reported but excluded from the official score.

Macro groups, frozen for v1.0 after inspecting the distribution:

| Group | Range | Records | Papers |
|---|---|---:|---:|
| low | ≤ 30 °C | 124 (13.8%) | 69 |
| moderate | 30–50 °C | 363 (40.4%) | 167 |
| high | 50–70 °C | 349 (38.8%) | 104 |
| very_high | > 70 °C | 63 (7.0%) | 30 |

Macro accuracy exists because the distribution is lopsided. A model that always
recommends 40/50/60 °C does respectably on micro accuracy and badly on macro — and the
cold and very hot cases are often the interesting ones.

## The leaderboard page

`index.html` at the repository root renders the leaderboard, dataset statistics and the
scoring method, reading `results/<version>/leaderboard.json` over a relative path — no
build step, no backend, and no dependency on an external host. The same page renders all
three tasks: `?task=temperature` (the default), `?task=ph` and `?task=biodegradation`.

Enable it once, under **Settings → Pages**:

| Setting | Value |
|---|---|
| Source | **Deploy from a branch** |
| Branch | `main` |
| Folder | **`/ (root)`** |

"Deploy from a branch" is deliberate: it needs no Actions workflow and no write
permission on `GITHUB_TOKEN`, so it works even where an organisation policy restricts
workflow permissions. The site then appears at
`https://openplastic-org.github.io/openplastic_benchmark/`, and updates whenever the
leaderboard is committed.

`.nojekyll` is present so GitHub serves the files as they are rather than running them
through Jekyll, which would skip paths beginning with an underscore.

To preview locally — the page fetches JSON, so it must be served over HTTP rather than
opened from disk:

```bash
python -m http.server 8742
```

Another site can consume the same data cross-origin; `raw.githubusercontent.com` sends
`access-control-allow-origin: *` with a five-minute cache:

```
https://raw.githubusercontent.com/OpenPlastic-org/openplastic_benchmark/main/results/v1.0.1/leaderboard.json
```

## How a submission gets evaluated

Open a pull request adding a directory under `submissions/`. CI validates its structure
against synthetic fixtures; a maintainer reads the code, because it will be executed;
and **merging to `main` triggers evaluation and publication automatically**. Only the
changed submission is re-run — everything already on the board keeps its score.

The work is split across two jobs deliberately. Evaluation runs with `contents: read`
and no git credentials on disk, so third-party code never shares an environment with a
token that could push. Publication has write access but runs no submitted code, and
re-verifies every result file — recomputing the score rather than trusting it — before
committing.

| Workflow | Trigger | Runs submitted code | Permissions |
|---|---|---|---|
| `validate.yml` | pull request, push to main | fixtures only | read |
| `evaluate.yml` → job `evaluate` | push to main under `submissions/**`, or manual | **yes** | read |
| `evaluate.yml` → job `publish` | after the above | no | write |
| `publish.yml` | manual | no | write |

## Repository layout

```
data/dataset/     historical datasets; Data 1.0-Data 1.6 keep their original paths
data/master/      Data 2.0 unified master plus the Data 2.1 manifest/audit (payload via release asset)
data/features/    precomputed enzyme embeddings, keyed by enzyme_id
data/splits/      frozen historical folds; the unified master uses its own shared split
src/benchmark/    dataset loading, splitting, metrics, scoring, validation, evaluator
src/models/       the reference baseline (copy it to start) and submitted models
results/          leaderboards, dataset statistics, per-model results and predictions
scripts/          dataset export, split generation, leaderboard, verification
index.html        the leaderboard page served by GitHub Pages
tests/            test suite, including leakage, metric and catalog correctness
```

Compatibility links keep the old `benchmark/`, `dataset/`, `features/`, `splits/` and
`submissions/` paths working.

## Honesty about what a score here means

All benchmark data is public, including the labels. These results show performance
**under a declared protocol**, not blind-test performance. Nothing stops a participant
from fitting on the test papers and reporting the result; the protections are the fixed
splits, the required disclosure of external data, and public code.

The sharpest practical risk is external data. Several published enzyme-temperature
predictors are trained on BRENDA, which shares records with this benchmark — one such
predictor overlaps 15% of these labels. If you use an external model or dataset, declare
it in `metadata.json` and check the overlap. The honest move is to report both the raw
result and one with the overlapping records masked.

## Versioning

Datasets and protocols are versioned independently. Once published, a version's data,
splits, grid, metrics and weights are immutable; new data means a new dataset version.
Past results stay in place so historical rankings remain readable.

## Licence

Code: MIT. OpenPlastic data: CC BY 4.0, inherited from PlasticDB. The supplied
PAZY export has no licence declaration; no combined licence is asserted —

> Gambarini V, Pantos O, Kingsbury JM, Weaver L, Handley KM, Lear G (2022). PlasticDB: a
> database of microorganisms and proteins linked to plastic biodegradation. *Database*,
> 2022:baac008.

## Biodegradation percentage task

The unified [biodegradation leaderboard](index.html?task=biodegradation) asks a third
question: **how much of a plastic degrades**, measured as mass loss, depolymerization
or conversion percentage. Under `biodegradation_v0.2`, one endpoint-aware model is
fitted per fold and every model receives one **Degradation Index**: 45% mass-loss score
+ 45% depolymerization score + 10% conversion score, where each endpoint score is
`100 − MAE`. Endpoint identity is preserved inside the model and in the published
endpoint metrics, but it is never a prediction-time feature and raw percentage labels
are never pooled across endpoints. Inputs are enzyme sequence and polymer information
only; temperature, pH, buffer, reaction time and enzyme concentration are excluded. A
full run fits one model on each of three repeats of five paper-held-out folds, with any
model selection inside the training papers only. MAE and RMSE are in percentage points,
R² is reported, and Score = 100 − MAE. Conversion receives only 10% of the index
because just six papers label it and it is exploratory; four shared folds carry no
conversion labels.

The current board is `results/biodegradation/v0.0.14/`, evaluated on the Data 2.0
master degradation view (`data/master/v0.0.1/views/degradation/`) with the same shared
paper-level split as temperature and pH (5,243 labels over 241 papers; 2,151 mass loss,
1,782 depolymerization and 1,310 conversion). `leaderboard.json` and `leaderboard.csv`
rank the Degradation Index and retain each endpoint's MAE, RMSE, R², paper-macro MAE
and coverage; the model page expands those endpoint details. The archived Data 2.0
endpoint-only board remains at `results/biodegradation/v0.0.11/` with its declared
45/45/10 weighted summary, and the Data 1.6 board at
`results/biodegradation/v0.1.0/` under its original protocol and names.

The degradation board uses the same three-model roster as the other tasks.

| Canonical ID | Display name |
| --- | --- |
| `enzyme_prior` | Enzyme Prior |
| `ridge_regression` | Ridge Regression |
| `biodegradation_reg_kernel` | LightGBM |

Polymer Median Prior, Enzyme–Polymer Lookup, `biodegradation_seqpoly` and
`biodegradation_seqpoly_duo` remain implemented and preserved in the run history and in
every published result, but are excluded from the active board.

`Enzyme Prior` is the identity-only endpoint-aware reference: it keeps one mean per
endpoint and sends an unseen enzyme to that endpoint's global fold mean, never to
another endpoint or a polymer group. `train(optimal_data, pairwise_data)` is called
once per fold with every endpoint;
`predict(model, sample, endpoint)` is asked for the held-out record's endpoint and
returns one percentage. The endpoint routes the prediction exactly as the old
separate per-endpoint models did, but it is not in `sample`.
`scripts/evaluate_unified_degradation.py` applies the frozen `biodegradation_v0.2`
protocol to the shared split, verifies that no outcome field reaches the inputs, and
writes the `results/biodegradation/v0.0.14/models/<id>.json` inputs for
`scripts/make_biodegradation_leaderboard.py`:

```bash
.venv/bin/python scripts/evaluate_unified_degradation.py --model active
.venv/bin/python scripts/evaluate_unified_degradation.py --model biodegradation_seqpoly \
    --limit-folds 1 --no-track --out /tmp/seqpoly_smoke.json
.venv/bin/python scripts/verify_biodegradation_results.py --version v0.0.14
.venv/bin/python scripts/make_biodegradation_leaderboard.py --version v0.0.14
```

A `--limit-folds` run is partial, is written under
`results/biodegradation/v0.0.14/smoke/` by default, and is never publishable. A model is
still fitted on folds where one endpoint has no labels; that endpoint is reported as
empty for the fold rather than silently fitted, and every endpoint still covers all of
its papers in every repeat. Existing result files are never overwritten without an
explicit `--overwrite`.

See the [Data 2.0 degradation dataset card](data/master/v0.0.1/views/degradation/dataset_card.md),
[input schema](data/master/v0.0.1/views/degradation/feature_schema.json), the
[LightGBM sequence–polymer ensemble](submissions/biodegradation_seqpoly_duo/README.md),
the [LightGBM residual kernel](submissions/biodegradation_reg_kernel/README.md), the
[ridge–forest–boosting model](submissions/biodegradation_seqpoly/README.md), and the
[polymer-only baseline](submissions/biodegradation_baseline_polymer_only/README.md).
The baseline predicts each polymer's training median and is the bar a model has to
clear.
