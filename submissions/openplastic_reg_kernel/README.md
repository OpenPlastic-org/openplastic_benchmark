# OpenPlastic reg_kernel

The model the OpenPlastic website serves, ported to the benchmark interface.

## Approach

1. A LightGBM L1 regressor predicts one temperature from the record's features.
2. That point is spread across the eight candidates using the regressor's own error
   distribution, measured on a slice of **training papers** held back inside `train`.
3. The candidates are ranked by the resulting probability; the top three are returned.

Spreading by measured residuals rather than an assumed shape is what makes the three
recommendations sensible: the band is as wide as the model's mistakes actually are.

## Why not a classifier over the eight candidates

Temperature is ordered — 50 °C is adjacent to 60 °C and far from 20 °C. A regressor
knows that inherently; an 8-way classifier has to rediscover it from a few hundred
labels. In the upstream repository the classifier scored several points lower.

## External data

None at evaluation time. The ESM-2 sequence components are precomputed features that
ship with the benchmark, so no pretrained weights are loaded while the model runs.

## Reproducing

```bash
python -m benchmark.evaluate --model submissions/openplastic_reg_kernel
```
