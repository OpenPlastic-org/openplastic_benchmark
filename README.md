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

## Current leaderboard (dataset v1.0, protocol v1.0)

| Rank | Model | Score | Micro top-1 | Micro top-3 | Macro top-1 | Macro top-3 | Top-1 MAE |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | OpenPlastic-RegKernel | **58.04** | 0.458 | 0.838 | 0.390 | 0.761 | 8.46 °C |
| 2 | Baseline-PlasticOnly | 41.62 | 0.306 | 0.717 | 0.235 | 0.541 | 13.65 °C |
| 3 | Baseline-NoInput | 39.36 | 0.301 | 0.710 | 0.194 | 0.447 | 13.51 °C |

Machine-readable: [`results/v1.0/leaderboard.json`](results/v1.0/leaderboard.json),
[`leaderboard.csv`](results/v1.0/leaderboard.csv).

Read it with the baselines in mind. Recommending the three commonest temperatures and
ignoring every input already reaches 71% at three trials; the gap that a model has to
earn is the one above that line, and the macro columns are where it shows most.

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
git clone https://github.com/<owner>/openplastic-benchmark.git
cd openplastic-benchmark
pip install -r requirements.txt
python -m pytest tests/ -q
```

```bash
python -m benchmark.evaluate --model submissions/baseline_plastic_only
```

Build your own by copying [`submissions/template/`](submissions/template/) and filling
in two functions:

```python
def train(optimal_data, pairwise_data):
    """Fit on this fold's training records; return whatever predict() needs."""

def predict(model, sample):
    """Return exactly three distinct temperatures from the grid, best first."""
```

See [CONTRIBUTING.md](CONTRIBUTING.md) to submit.

## The data

| File | Records | Papers | One record is |
|---|---:|---:|---|
| [`optimal_temperature.jsonl`](dataset/v1.0/) | 899 | 300 | a reported best temperature for one setting |
| [`temperature_pairs.jsonl`](dataset/v1.0/) | 12,427 | 240 | "at this setting, T1 beat T2" |

Derived from [PlasticDB](https://v2.plasticdb.org) release 2026.48 (CC BY 4.0). Every
record is a real published experiment. Missing values are `null` and are never filled
with zero. Sequence embeddings ship separately in
[`features/enzyme_embeddings.parquet`](features/), keyed by `enzyme_id`.

[`dataset/v1.0/feature_schema.json`](dataset/v1.0/feature_schema.json) documents every
field: type, unit, provenance, completeness, and whether it is known before an
experiment runs.

Two things about the pairwise file:

- A comparison is **not** an optimum. A sweep over five temperatures yields ten
  comparisons from one experiment: 12,427 comparisons come from 1,588 experiments.
- 79% of the sweeps behind them tested only two temperatures. Such a pair is decent
  evidence of a preference and poor evidence of an optimum.

## Evaluation

Three repeated splits × five folds = **15 train/test evaluations**, grouped by
`paper_id`. The splits are fixed in
[`splits/v1.0/cross_paper.json`](splits/v1.0/cross_paper.json) and identical for every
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
https://raw.githubusercontent.com/OpenPlastic-org/openplastic_benchmark/main/results/v1.0/leaderboard.json
```

## Repository layout

```
dataset/v1.0/     JSONL records, feature schema, provenance and checksums
features/         precomputed enzyme embeddings, keyed by enzyme_id
splits/v1.0/      the frozen cross-validation folds
benchmark/        dataset loading, splitting, metrics, scoring, validation, evaluator
submissions/      template, baselines, and submitted models
results/v1.0/     leaderboards, dataset statistics, per-model results and predictions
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

Code: MIT. Data: CC BY 4.0, inherited from PlasticDB —

> Gambarini V, Pantos O, Kingsbury JM, Weaver L, Handley KM, Lear G (2022). PlasticDB: a
> database of microorganisms and proteins linked to plastic biodegradation. *Database*,
> 2022:baac008.
