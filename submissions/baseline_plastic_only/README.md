# Baseline-PlasticOnly

The reference baseline, and the submission to copy when starting your own.

```bash
cp -r submissions/baseline_plastic_only submissions/my_model
```

It is a complete working submission — not a stub — so you can run it, change one thing,
and see the number move.

## What it does

For each polymer, it takes the best temperatures reported for that polymer in the
current training fold and picks the three grid points covering the most of them.
Polymers with fewer than eight training labels fall back to the global order.

The selection is greedy by *additional* labels covered, not by raw frequency. With a
5 °C tolerance on a 10 °C grid, the three most frequent grid points are usually
neighbours covering the same labels; greedy selection spreads the three recommendations
out, which is the point of being allowed three experiments.

## Why this is the bar

It uses nothing but the polymer, and still reaches roughly 71% at three trials, because
the label distribution is concentrated in 40–60 °C. A model that cannot beat it has
learned nothing from the enzyme or the assay conditions.

Its weakness is the obvious place to improve: it gives the same answer for every enzyme
on a given polymer, so it does badly on macro accuracy, where the cold (≤30 °C) and very
hot (>70 °C) groups live. 40% of the score sits there.

## What is unused and available

| Signal | Status |
|---|---|
| `features` — 42, incl. ESM-2 components, melting temperature, pH, crystallinity | unused |
| `enzyme_sequence` | unused |
| 12,427 pairwise comparisons | unused |
| `polymer` | the only thing it reads |

## Running it

```bash
python -m benchmark.evaluate --model submissions/baseline_plastic_only
```

Full protocol, 15 evaluations, a few seconds. See [CONTRIBUTING.md](../../CONTRIBUTING.md)
to submit your own.
