# Baseline-PolymerOnly

The reference baseline for the biodegradation percentage task, and the submission to
copy when starting your own.

```bash
cp -r src/models/biodegradation_baseline_polymer_only src/models/my_model
```

It is a complete working submission — not a stub — so you can run it, change one
thing, and see the number move.

## What it does

For each polymer, it takes the median reported degradation percentage for that polymer
in the current training fold and predicts it. Polymers with fewer than eight training
labels fall back to the median of all training labels; the same fallback handles an
unseen polymer at prediction time.

The evaluator fits and scores mass loss, depolymerization and conversion separately, so
this one small model is trained once per endpoint. It never sees the endpoint as a
feature.

## Why this is the bar

It uses nothing but the polymer. Because degradation percentages are bounded and
strongly skewed, the median is a more stable summary than the mean. A model that cannot
beat it has learned nothing from the enzyme sequence, the ESM-2 components or the
polymer class.

Its weakness is the obvious place to improve: it gives the same answer for every enzyme
on a given polymer and cannot use polymer class. Paper-macro MAE shows this clearly,
because papers studying unusual polymers or conditions are not helped by a typical
value.

## What is unused and available

| Signal | Status |
|---|---|
| `enzyme_sequence` | unused |
| `sequence_embedding` — 16 supplied ESM-2 components | unused |
| `polymer_class` | unused |
| `polymer` | the only thing it reads |
| `paper_id` | training-only grouping for validation; never a feature |

Temperature, pH, buffer, reaction time, enzyme concentration, endpoint, provenance and
all other assay conditions are excluded from the model inputs by the benchmark.

## Running it

```bash
.venv/bin/python -m benchmark.biodegradation_evaluate \
  --model src/models/biodegradation_baseline_polymer_only
.venv/bin/python scripts/verify_biodegradation_results.py
.venv/bin/python scripts/make_biodegradation_leaderboard.py
```

Full protocol: three repeats × five paper-held-out folds per endpoint, 45 fits total.
See [CONTRIBUTING.md](../../CONTRIBUTING.md) to submit your own.

## Full evaluation

| Endpoint | Labels | Papers | MAE (pp) | RMSE (pp) | R² | Score |
|---|---:|---:|---:|---:|---:|---:|
| mass_loss_percent | 2151 | 138 | 28.590 | 34.871 | -0.156 | 71.410 |
| depolymerization_percent | 1782 | 118 | 30.189 | 34.631 | -0.093 | 69.811 |
| conversion_percent | 1310 | 6 | 20.789 | 21.002 | -19.837 | 79.211 |

The conversion track is exploratory and dominated by one paper. Its labels are mostly
near zero, so the median is a strong constant predictor there; this baseline currently
beats the sequence model on that track, which is exactly why the conversion score should
not be read as evidence of generalization. Mass loss and depolymerization are the
informative tracks, and there the sequence model is ahead.

R² is negative on every endpoint: these restricted-input results do not demonstrate
useful cross-paper generalization. Scores are 100 minus MAE, not accuracy percentages.

[Complete verified results, OOF predictions and audits](../../results/biodegradation/v0.1.0/models/biodegradation_baseline_polymer_only.json).
