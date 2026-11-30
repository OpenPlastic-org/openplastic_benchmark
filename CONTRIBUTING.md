# Submitting a model

## 1. Copy the baseline

```bash
cp -r submissions/baseline_plastic_only submissions/my_model
```

Start from `baseline_plastic_only` rather than an empty skeleton: it is a complete
working submission that scores on the leaderboard, so you can run it first, change one
thing, and watch the number move.

Fill in `model.py`, `metadata.json`, `requirements.txt` and `README.md`. The directory
name becomes your submission id, so use lowercase with underscores.

## 2. Implement two functions

```python
def train(optimal_data, pairwise_data):
    """Fit on the training portion of both datasets; return the trained model."""

def predict(model, sample):
    """Return exactly three distinct temperatures from the grid, best first."""
```

`train` gets the training records of both datasets as lists of parsed JSON objects,
labels included. Papers in the test fold have already been removed from both, so you
may use everything you are given.

`predict` gets one record with the target, anything derived from it, and the source
identifiers stripped out. It keeps `polymer`, `enzyme_id`, `enzyme_sequence`,
`organism` and `features`.

Return three distinct values from the grid in `benchmark/config.yaml`
(20–90 °C in 10 °C steps), ordered best first:

```python
[60.0, 70.0, 50.0]
```

Optionally also implement:

```python
def score_temperature(model, sample, temperature):
    """Relative degradation score at one temperature — higher is better."""
```

It adds a pairwise-accuracy diagnostic column. It does not affect your score, and
leaving it out costs you nothing on the leaderboard.

## 3. Rules

**Fit everything inside `train`.** Hyperparameter choices, feature selection, scaling,
imputation, calibration — all of it, from the data you were handed. If you need
validation data, hold back whole papers from your training set; `train` receives
`paper_id` for exactly this reason. Fitting anything on the full dataset is leakage, and
it will make your score meaningless rather than high.

**Declare external data and pretrained models** in `metadata.json`, with URLs. This
matters more than it sounds. Several published enzyme-temperature predictors are trained
on BRENDA, which overlaps this benchmark: one of them covers 15% of the labels here, and
agrees with the target within 1 °C on a quarter of those. Our paper-level splits cannot
detect that, because an external model's training set is not ours to hold out.

If you use such a model, check the sequence overlap against our enzymes and report both
the raw result and one with the overlapping records masked. A smaller honest number is
worth more than a larger unexplained one.

**Budget.** `train` is called 15 times. Keep it under roughly 30 minutes per fold and
8 GB.

**Determinism.** Seed your randomness so your result can be reproduced.

## 4. Check it locally

```bash
python tools/validate_submission.py --model submissions/my_model   # synthetic fixtures
python -m benchmark.evaluate --model submissions/my_model          # the real protocol
```

The first is what CI runs on your pull request and uses no real labels. The second is
the official evaluation and takes a few minutes for a light model.

Useful while iterating:

```bash
python -m benchmark.evaluate --model submissions/my_model --limit-folds 2
```

Scores from a partial run are **not** comparable with the leaderboard and are rejected
at publication.

## 5. Open a pull request

Include your submission directory and nothing else — do not edit `dataset/`, `splits/`,
`benchmark/` or `results/` in the same PR.

In the description, say what the model does, what external data it uses, and what you
expect it to be good or bad at.

Then:

1. CI validates structure and output format against synthetic fixtures.
2. A maintainer reviews the code — it will be executed, so it is read first.
3. A maintainer dispatches the evaluation workflow, which runs the real protocol.
4. A separate publication workflow verifies the result and rebuilds the leaderboard.

Evaluation and publication are deliberately separate: the job that runs your code has
read-only permissions and no secrets, and cannot write its own score.

## What makes a good submission

Beating `Baseline-PlasticOnly` is the bar, and it is lower than it looks: using nothing
but the polymer already reaches about 71% at three trials, because the labels concentrate
in 40-60 C.
The headroom is in:

- **Macro accuracy.** The dataset is dominated by 40–60 °C. Models that handle the cold
  tail (≤30 °C, 124 records) and the hot tail (>70 °C, 63 records) gain the most, and
  40% of the score sits there.
- **First-trial accuracy.** Half the weight is on top-1, and the best model so far is
  right 46% of the time.
- **The pairwise data.** 12,427 comparisons against 899 labels. Nothing has yet turned
  that volume into a clear gain — in the upstream work an ensemble with a pairwise model
  moved top-3 by less than a point. There is room for a better idea.

## Reporting a problem with the data

Open an issue. Corrections are welcome, but published dataset versions are immutable:
fixes land in the next version, with the old one kept so past results stay readable.
