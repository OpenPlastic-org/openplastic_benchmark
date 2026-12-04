# OpenPlastic Benchmark

An open benchmark for recommending **which temperatures to try** when degrading a
plastic with an enzyme or a microorganism.

Given an enzyme, a polymer and the known assay conditions, a model returns **three
temperatures** ordered by priority. It scores well when one of those three is the
temperature the original study reported as best. Three recommendations, because a lab
can usually afford a few trials — and because, on this data, one is demonstrably not
enough.

Everything is public: the data, the splits, the evaluator, the submitted models and the
results. No server, no database, no paid infrastructure — GitHub repositories, Actions
and Pages only.

## Current leaderboard (dataset v1.0.1, protocol v1.0)

The v1.0.1 leaderboard is regenerated from evaluations on the v1.0.1 scored files.
Historical [v1.0 results](results/v1.0/leaderboard.json) remain available.

Machine-readable: [`results/v1.0.1/leaderboard.json`](results/v1.0.1/leaderboard.json),
[`leaderboard.csv`](results/v1.0.1/leaderboard.csv).

Read it with the baseline in mind. `Baseline-PlasticOnly` uses nothing but the polymer
and still reaches about 71% at three trials, because the labels concentrate in 40-60 C.
The gap a model has to earn is the one above that line, and the macro columns are where
it shows most.

## Second task: optimal pH (trial)

The same machinery now also scores a second question: **which pH to try**. Given the
same kind of record, a model returns **one continuous optimal-pH value** — no rounding,
no prediction grid; the evaluator scores it exactly as returned. Labels come from two
sources, each contributing only what it can support: PlasticDB's reported optima
(`A_reported`) and PAZY activity-vs-pH sweeps reduced to the unique maximum of one
condition-matched experiment (`C_pazy_series`; a single assay pH is never interpreted as
an optimum).

The task is fully independent of the temperature benchmark — its own files
(`dataset/ph/`), splits (`splits/ph/`), config (`benchmark/ph_config.yaml`), evaluator
(`python -m benchmark.ph_evaluate`), leaderboard builder (`tools/make_ph_leaderboard.py`)
and results tree (`results/ph/`). No temperature file, split, score or workflow default
is modified. On the site, switch tasks with the pills next to the logo (`?task=ph`).
Results are versioned independently of the dataset (as with temperature): the current
board is `results/ph/v0.5.0/` (protocol `ph_v0.5`, buffer-free inputs). The previous
`results/ph/v0.4.0/` board and the published ph_v0.4
(`results/ph/v0.3.0/`), ph_v0.3 (`results/ph/v0.2.0/`) and ph_v0.2 (`results/ph/v0.1.0/`)
results are frozen archives (each still verified under its own protocol).

The model-facing [pH feature schema](benchmark/ph_feature_schema.json) excludes all
buffer information: raw text, type, composition, concentration and buffer-derived
pH. Both optimal-label and pairwise training inputs, plus prediction inputs, pass
through the same allowlist. Stored datasets, experimental labels, paper splits and
scoring are unchanged. All existing pH models are retrained on all 15 folds; the
leaderboard keeps its established model lineup. Previous results remain archived.

Trial status (protocol `ph_v0.5`, dataset `ph v0.2.0`): 1,983 optima over 301 papers
(469 PlasticDB reported + 1,149 from PlasticDB condition-matched pH series + 365 PAZY
sweep-derived; 21,443 within-setting comparisons as a secondary file; 47,979 auxiliary
activity-at-pH records that are never labels). Three reference baselines ship under
`submissions/ph_*`.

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
build step, no backend, and no dependency on an external host.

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
dataset/v1.0.1/     JSONL records, feature schema, provenance and checksums
features/         precomputed enzyme embeddings, keyed by enzyme_id
splits/v1.0.1/      the frozen cross-validation folds
benchmark/        dataset loading, splitting, metrics, scoring, validation, evaluator
submissions/      the reference baseline (copy it to start) and submitted models
results/v1.0.1/     leaderboards, dataset statistics, per-model results and predictions
tools/            dataset export, split generation, leaderboard, verification
index.html        the leaderboard page served by GitHub Pages
tests/            32 tests, including leakage and metric correctness
```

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

The independent [biodegradation leaderboard](biodegradation.html) uses enzyme
sequence and polymer information only, with separate mass-loss, depolymerization
and conversion percentage tracks. It excludes temperature, pH, buffer, reaction
time and enzyme concentration. Each track runs three repeats of five paper-held-out
folds; model selection uses only inner training-paper validation. MAE and RMSE are
in percentage points, R² is reported, and Score = 100 − MAE. No aggregate score
combines incompatible endpoints. Conversion is exploratory because only six papers
remain after conservative extraction and overlap checks.

See the [dataset card](dataset/biodegradation/v0.1.0/dataset_card.md),
[input schema](dataset/biodegradation/v0.1.0/feature_schema.json), the
[sequence-and-polymer model](submissions/biodegradation_seqpoly/README.md), and the
[polymer-only baseline](submissions/biodegradation_baseline_polymer_only/README.md).
The baseline predicts each polymer's training median and is the bar a model has to
clear. This task has its own evaluator, splits, results and CI workflow; temperature
and pH benchmark data and scores stay unchanged.
