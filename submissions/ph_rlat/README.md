# OpenPlastic-RLAT

An optimal-pH recommendation model for the OpenPlastic pH benchmark, inspired by the
**Residual Light Attention (RLAT)** architecture of
[EpHod](https://www.nature.com/articles/s42256-025-01026-6) (Gado et al., npj Systems
Biology and Applications, 2025) and retrained from scratch on OpenPlastic's own data.

## What is reused from EpHod — and what is not

Reused (architecture only):

- **LightAttention**: convolution-generated values and weights, masked softmax over
  the residue axis, attention-weighted sum concatenated with max pooling.
- **ResidualDense**: `Linear → BatchNorm → ELU → Dropout` with a skip connection.
- The overall `LightAttention → BatchNorm → Dropout → ResidualDense blocks → Linear`
  shape, scaled down for this dataset's size.

Not reused (per the phase rules):

- the EpHod prediction pipeline (`ephod/run.py` is never executed),
- EpHod's test sequences,
- EpHod's pretrained pH-regression weights,
- EpHod's supervised pH training data (1.9M pHenv proteins, 9,855 pHopt enzymes).

Every trainable parameter is initialised and trained here, per evaluation fold, on
OpenPlastic pH labels only.

## Architecture

```
enzyme sequence
  └─ frozen ESM-2 35M per-residue embedding (480-d, final layer)
       └─ fixed seeded random projection 480 → 128          (shipped cache)
            └─ learned per-residue projection 128 → 64
                 └─ LightAttention (kernel 9) → pooled (attention-sum ⊕ max, 128-d)
                      └─ BatchNorm → Dropout
                           └─ concat [ polymer embedding (16-d, learned),
                                       sequence-presence flag, log sequence length ]
                                └─ ResidualDense × (1–2)   → Linear → continuous pH
```

**Polymer identity** (PET, PLA, PHB, …) is a learned embedding concatenated before the
residual head — the EpHod architecture has no polymer input, so this is the model's
main domain adaptation for OpenPlastic. Rows without a sequence (PAZY records with no
exact sequence match) are handled by the presence flag + zero embedding; unseen
polymers map to a learned `<unk>` slot; missing polymers to a `<missing>` slot.

The point prediction is ranked against the official 0.5-step grid (3.0–11.0) and the
three nearest distinct grid points are returned; `score_ph` scores any pH with a
Gaussian plausibility (σ = 0.5, the protocol's soft sigma) around the same point, so
the pairwise diagnostic uses the same ordering as the recommendations.

## Sequence embeddings

`features/enzyme_embeddings.parquet` could not serve: it is **mean-pooled** (16 PCs of
mean-pooled ESM-2 35M + variant-shift components; no residue axis) and PAZY rows carry
no `enzyme_id`. RLAT needs the residue axis, so this submission ships

- `esm2_35m_residue_embeddings.npz` — per-residue ESM-2 35M (frozen, final layer)
  states for all 1,089 unique sequences in `dataset/ph/v0.2.0` (optimal labels +
  comparisons), fixed-seed random-projected 480 → 128, float16, keyed by the sha256 of
  the raw sequence string (~79 MB).

The cache is a deterministic function of sequence content only (a pre-experiment
input), so shipping it leaks nothing and evaluation needs **no network, no ESM
download, and no EpHod artifacts**. `build_embedding_cache.py` documents and reproduces
it (requires the optional `fair-esm` package; not needed at evaluation time). Raw
states are cached, never fitted: the projection is a fixed seeded linear map, and all
other preprocessing is learned inside `train()` on training rows only.

## Training protocol

- The evaluator hands over one fold's training papers; `train()` holds back a
  **quarter of the training papers (never rows)** for early stopping and
  hyperparameter selection over a small fixed grid (dropout, learning rate, number of
  residual blocks, pairwise term on/off and its weight).
- The winning configuration is refitted on **all** training rows for the selected
  number of epochs.
- Labels are the continuous `best_ph` values exactly as shipped — never snapped or
  quantized during training.
- An optional pairwise preference term (weighted hinge on the point prediction over
  the benchmark's own 21,443 comparisons, deduplicated per (sequence, polymer) unit)
  lets the model use the comparison data the protocol scores it on.
- Deterministic seeds; sequences truncated to 512 residues (upper ~5% tail); MSE +
  Adam; reduce-lr and early stopping on the held-back papers, in the spirit of EpHod's
  training loop.
- Device: Apple-Silicon **MPS** when available, else CUDA, else CPU.

## Files

| file | purpose |
|---|---|
| `model.py` | the submission (`train` / `predict` / `score_ph`) |
| `esm2_35m_residue_embeddings.npz` | shipped deterministic sequence-embedding cache |
| `build_embedding_cache.py` | provenance: rebuilds the cache (offline, optional `fair-esm`) |
| `metadata.json` | submission metadata (declares the frozen ESM-2 extractor) |
| `requirements.txt` | `torch`, `numpy` |

## Data contribution

Trained on the eligible deduplicated union of PlasticDB and PAZY exactly as shipped in
`dataset/ph/v0.2.0`: 1,983 optimal-pH labels (469 `A_reported` + 1,149
`B_plasticdb_series` from PlasticDB, 365 `C_pazy_series` from PAZY) and 21,443 pairwise
comparisons. Ordinary assay pH values are never used as labels.
