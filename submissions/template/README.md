# My Temperature Model

One paragraph: what the model does and why it should work.

## Approach

How it uses the optimal-temperature data, the pairwise data, or both.

## External data and pretrained models

List anything beyond the benchmark datasets, with URLs, and state whether it could
overlap the benchmark labels. Say "none" if there is none. Several published enzyme
temperature predictors are trained on BRENDA, which shares records with this benchmark —
if you use one, check and declare the overlap.

## Reproducing

```bash
python -m benchmark.evaluate --model submissions/my_model
```
