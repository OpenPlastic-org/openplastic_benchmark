# Precomputed features

Large per-enzyme features live here rather than in the JSONL records, keyed by the
stable `enzyme_id` that every dataset record carries.

## `enzyme_embeddings.parquet`

1,456 enzymes × 21 components:

| Columns | What they are |
|---|---|
| `esm_pc0` … `esm_pc15` | 16 principal components of the mean-pooled ESM-2 (35M) embedding |
| `esm_dpc0` … `esm_dpc3` | 4 components of the variant-minus-parent embedding shift; 0 for wild types |
| `esm_delta_norm` | magnitude of that shift |

```python
import pandas as pd
emb = pd.read_parquet("features/enzyme_embeddings.parquet").set_index("enzyme_id")
vec = emb.loc["wt_00009"]
```

The same values also appear inline in each record's `features`, so a model can ignore
this file entirely. It exists for models that want to work with the embedding matrix
directly.

## Computing your own

`enzyme_sequence` is on every record, so any protein language model can be run over the
dataset. Declare it in your `metadata.json` — and if it was trained on enzyme
temperature data, check the overlap with these labels before trusting a gain.
