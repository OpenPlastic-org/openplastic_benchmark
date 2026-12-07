"""Build the frozen-ESM residue-embedding cache shipped with OpenPlastic-RLAT.

Computes per-residue embeddings for every unique enzyme sequence in the pH dataset
(dataset/ph/v0.2.0/optimal_ph.jsonl + ph_pairs.jsonl) with a FROZEN ESM-2 35M
encoder (facebook/esm2_t12_35M_UR50D, final layer), then applies a FIXED seeded
random projection 480 -> 128 (not fitted on any data, so it cannot leak) and stores
float16 arrays in an .npz keyed by the sha256 of the raw sequence string.

Why a cache: EpHod-style Residual Light Attention needs the residue axis, but the
benchmark's shipped features (features/enzyme_embeddings.parquet) are MEAN-POOLED
(16 PCs of ESM-2 35M + variant-shift components) and carry no residue axis, and
PAZY rows have no PlasticDB enzyme_id to join on. This cache is computed once,
offline, from sequence content only (a pre-experiment input), so shipping it leaks
nothing and evaluation never needs the ESM weights or network access.

Determinism: the encoder runs in eval() mode (no dropout) and the projection is a
seed-fixed linear map. Regenerating on another device reproduces the same values up
to float non-associativity; the shipped file is the canonical cache.

This script is provenance only - model.py never runs it and never loads ESM.
It requires the optional `esm` package (pip install fair-esm) and downloads the
ESM-2 35M weights on first use; it is NOT in requirements.txt.

    .venv/bin/python src/models/ph_rlat/build_embedding_cache.py
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATASET = ROOT / "data" / "dataset" / "ph" / "v0.2.0"
OUT = HERE / "esm2_35m_residue_embeddings.npz"

ESM_MODEL = "esm2_t12_35M_UR50D"
ESM_LAYER = 12                    # final encoder layer of the 12-layer 35M model
PROJ_IN, PROJ_OUT, PROJ_SEED = 480, 128, 0
BATCH = 8


def main() -> int:
    seqs: set[str] = set()
    for name in ("optimal_ph.jsonl", "ph_pairs.jsonl"):
        for line in open(DATASET / name):
            s = json.loads(line).get("enzyme_sequence")
            if s:
                seqs.add(s)
    seqs = sorted(seqs)
    print(f"unique sequences: {len(seqs)} "
          f"({sum(len(s) for s in seqs):,} residues)")

    import esm
    model, alphabet = esm.pretrained.esm2_t12_35M_UR50D()
    model.eval()
    batch_converter = alphabet.get_batch_converter()
    device = ("mps" if torch.backends.mps.is_available()
              else "cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    g = torch.Generator().manual_seed(PROJ_SEED)
    proj = torch.randn(PROJ_IN, PROJ_OUT, generator=g) * PROJ_IN ** -0.5
    proj = proj.to(device)

    arrays: dict[str, np.ndarray] = {}
    t0 = time.perf_counter()
    with torch.no_grad():
        for start in range(0, len(seqs), BATCH):
            chunk = seqs[start:start + BATCH]
            labels = [(f"s{i}", s) for i, s in enumerate(chunk)]
            _, _, tokens = batch_converter(labels)
            tokens = tokens.to(device)
            out = model(tokens, repr_layers=[ESM_LAYER], return_contacts=False)
            rep = out["representations"][ESM_LAYER]          # (B, L+2, 480)
            projected = rep[:, 1:-1, :] @ proj               # strip BOS/EOS, project
            projected = projected.float().cpu().numpy().astype(np.float16)
            for i, s in enumerate(chunk):
                arrays[hashlib.sha256(s.encode()).hexdigest()] = projected[i, :len(s)]
            done = start + len(chunk)
            if done % 160 == 0 or done == len(seqs):
                rate = done / (time.perf_counter() - t0)
                print(f"  {done}/{len(seqs)} ({rate:.1f} seq/s)", flush=True)

    meta = {
        "model": f"ESM-2 {ESM_MODEL} (frozen, final layer {ESM_LAYER})",
        "per_residue_dim_raw": PROJ_IN,
        "projection": f"fixed seeded random projection {PROJ_IN} -> {PROJ_OUT} "
                      f"(seed {PROJ_SEED}, scale {PROJ_IN}**-0.5, not data-fitted)",
        "dtype": "float16",
        "key": "sha256 of the raw sequence string",
        "n_sequences": len(arrays),
        "source": "data/dataset/ph/v0.2.0 optimal_ph.jsonl + ph_pairs.jsonl "
                  "(enzyme_sequence fields only)",
        "esm_package_version": getattr(esm, "__version__", "unknown"),
        "device_used": device,
        "purpose": ("shipped deterministic cache for OpenPlastic-RLAT; no ESM "
                    "weights are loaded or downloaded at evaluation time"),
    }
    arrays["__meta__"] = np.array(json.dumps(meta))

    np.savez_compressed(OUT, **arrays)
    size_mb = OUT.stat().st_size / 1e6
    digest = hashlib.sha256(OUT.read_bytes()).hexdigest()
    print(f"wrote {OUT.name}: {len(arrays) - 1} sequences, {size_mb:.1f} MB, "
          f"sha256 {digest[:16]}...")
    return 0


if __name__ == "__main__":
    sys.exit(main())
