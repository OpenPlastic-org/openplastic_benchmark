"""OpenPlastic-RLAT: Residual Light Attention over frozen ESM-2 for optimal pH.

An EpHod-inspired architecture (Gado et al., "EpHod: enzyme optimum pH prediction",
npj Systems Biology and Applications 2025,
https://www.nature.com/articles/s42256-025-01026-6) retrained FROM SCRATCH on this
benchmark's own labels:

    per-residue ESM-2 35M embedding (frozen, precomputed, shipped as an .npz cache)
      -> learned per-residue projection 128 -> 64                            [ours]
      -> LightAttention: conv-generated values + weights, masked softmax over the
         residue axis, attention-weighted sum (+) max pooling                [EpHod]
      -> BatchNorm + Dropout                                                 [EpHod]
      -> (+ learned polymer embedding, sequence-presence flag, log length)   [ours]
      -> ResidualDense blocks (Linear-BN-ELU-Dropout + residual)             [EpHod]
      -> Linear head -> continuous optimal pH                                 [ours]

What is NOT reused from EpHod, per the phase rules: its prediction pipeline, its
test sequences, its pretrained pH-regression weights, and its supervised pH
training data (1.9M pHenv + 9,855 pHopt labels). Only the lightweight architecture
is reused; every trainable parameter is initialised and trained here on OpenPlastic
pH labels (continuous best_ph preserved - never snapped during training) plus an
optional preference term on this benchmark's own pairwise comparisons.

The shipped embedding cache (esm2_35m_residue_embeddings.npz) is built offline by
build_embedding_cache.py from sequence content only: frozen ESM-2 35M final-layer
per-residue states under a fixed seeded random projection 480 -> 128. The shipped
features parquet could not serve here - it is MEAN-POOLED (no residue axis) and
PAZY rows carry no enzyme_id to join on. Sequences absent from the cache (e.g.
synthetic validator fixtures) fall back to a zero embedding + presence flag;
polymers unseen in training map to a learned <unk> slot. No network access and no
ESM weights are needed at evaluation time.

Training protocol (leakage rules): this fold's training papers only; a slice of
TRAINING papers (never rows) is held back for early stopping and hyperparameter
selection over a small fixed grid, then the selected configuration is refitted on
all training rows for the selected number of epochs. Deterministic seeds.
Sequences are truncated to 512 residues (~5% of sequences, upper tail) so padded
batches stay small on CPU-only CI runners. MPS / CUDA / CPU are auto-selected.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

GRID = np.array([3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0,
                 9.5, 10.0, 10.5, 11.0])
SOFT_SIGMA = 0.5            # score_ph plausibility width = the protocol's soft sigma
PAIR_MARGIN = 0.25          # pH units the point prediction must favour the preferred pH
EMB_DIM = 128               # width of the cached per-residue embeddings
NET_DIM = 64                # internal light-attention width after the projection
MAX_LEN = 512               # residue cap per sequence (upper tail only)
EMB_FILE = Path(__file__).resolve().parent / "esm2_35m_residue_embeddings.npz"
SEED = 0

BATCH = 32
PAIR_BATCH = 64
SEL_EPOCHS = 30             # per-config budget in the selection phase
SEL_PATIENCE = 5
REFIT_MIN_EPOCHS = 8
EARLY_PATIENCE = 10
LR_PATIENCE = 5
CAL_FRACTION = 0.25         # share of TRAINING papers held back for validation
MIN_PROPER = 40

# Small fixed grid; the winner is picked per fold on held-back training papers.
CONFIGS = [
    {"dropout": 0.4, "lr": 1e-3, "res_blocks": 2, "use_pairs": True, "pair_lambda": 0.25},
    {"dropout": 0.5, "lr": 3e-4, "res_blocks": 2, "use_pairs": True, "pair_lambda": 0.25},
    {"dropout": 0.3, "lr": 1e-3, "res_blocks": 1, "use_pairs": False},
    {"dropout": 0.5, "lr": 1e-3, "res_blocks": 2, "use_pairs": True, "pair_lambda": 0.5},
]

# ------------------------------------------------------------------ embeddings
_EMB: dict[str, np.ndarray] | None = None


def _load_embeddings() -> dict[str, np.ndarray]:
    global _EMB
    if _EMB is None:
        with np.load(EMB_FILE) as z:
            _EMB = {k: z[k] for k in z.files if k != "__meta__"}
    return _EMB


def _device() -> str:
    import torch
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _seq_key(seq: str) -> str:
    return hashlib.sha256(seq.encode()).hexdigest()


# ------------------------------------------------------------------ torch model
def _build_torch():
    import torch
    import torch.nn as nn

    class LightAttention(nn.Module):
        """EpHod's LightAttention: convolution-generated values and weights, masked
        softmax over positions, attention-weighted sum concatenated with max pool."""

        def __init__(self, dim: int, kernel_size: int):
            super().__init__()
            samepad = kernel_size // 2
            self.values_conv = nn.Conv1d(dim, dim, kernel_size=kernel_size,
                                         padding=samepad)
            self.weights_conv = nn.Conv1d(dim, dim, kernel_size=kernel_size,
                                          padding=samepad)
            self.softmax = nn.Softmax(dim=-1)

        def forward(self, x, mask):
            # x: (B, dim, L); mask: (B, L), 1 for real residues.
            # Robust masking: softmax over all positions, then zero + renormalise
            # (extreme -inf style fills are numerically unstable through the
            # conv/softmax backward pass, especially on MPS); the max-pool path
            # uses a moderate fill that no real activation can exceed.
            values = self.values_conv(x)
            weights = self.weights_conv(x)
            weights = self.softmax(weights)
            weights = weights * mask[:, None, :]
            weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            x_sum = torch.sum(values * weights, dim=-1)
            x_max, _ = torch.max(values.masked_fill(mask[:, None, :] == 0, -1e4),
                                 dim=-1)
            return torch.cat([x_sum, x_max], dim=1)

    class ResidualDense(nn.Module):
        """EpHod's ResidualDense: Linear -> BatchNorm -> ELU -> Dropout, plus skip."""

        def __init__(self, dim: int, dropout: float):
            super().__init__()
            self.dense = nn.Linear(dim, dim)
            self.batchnorm = nn.BatchNorm1d(dim)
            self.activation = nn.ELU()
            self.dropout = nn.Dropout(dropout)

        def forward(self, x):
            return x + self.dropout(self.activation(self.batchnorm(self.dense(x))))

    class RLATNet(nn.Module):
        """Residual Light Attention regressor with a polymer-identity input."""

        def __init__(self, n_polymer: int, poly_dim: int = 16, dim: int = NET_DIM,
                     kernel_size: int = 9, dropout: float = 0.4,
                     res_blocks: int = 2):
            super().__init__()
            self.project = nn.Linear(EMB_DIM, dim)
            self.light_attention = LightAttention(dim, kernel_size)
            self.batchnorm = nn.BatchNorm1d(2 * dim)
            self.dropout = nn.Dropout(dropout)
            self.polymer_embedding = nn.Embedding(n_polymer, poly_dim)
            head = 2 * dim + poly_dim + 2          # + presence flag + log length
            self.residual_dense = nn.ModuleList(
                ResidualDense(head, dropout) for _ in range(res_blocks))
            self.output = nn.Linear(head, 1)

        def forward(self, x, mask, poly_idx, seq_present, log_len):
            # x: (B, L, EMB_DIM) float32; mask: (B, L)
            h = self.project(x)                    # (B, L, dim)
            pooled = self.light_attention(h.transpose(1, 2), mask)
            z = self.dropout(self.batchnorm(pooled))
            extras = torch.cat([self.polymer_embedding(poly_idx),
                                seq_present[:, None], log_len[:, None]], dim=1)
            z = torch.cat([z, extras], dim=1)
            for block in self.residual_dense:
                z = block(z)
            return self.output(z).squeeze(-1)

    return torch, nn, RLATNet


# ------------------------------------------------------------------ encoding
def _encode_rows(rows: list[dict[str, Any]], vocab: dict[str, int],
                 emb: dict[str, np.ndarray]):
    """records -> (padded fp16 (B, L, EMB_DIM), mask, polymer idx, presence, loglen)."""
    import torch

    unk, missing = len(vocab), len(vocab) + 1
    mats, lens, polys, present, loglen = [], [], [], [], []
    for r in rows:
        seq = r.get("enzyme_sequence")
        if seq:
            a = emb.get(_seq_key(seq))
            if a is not None:
                a = a[:MAX_LEN]
                mats.append(torch.from_numpy(np.ascontiguousarray(a)))
                lens.append(a.shape[0])
                present.append(1.0)
            else:                                   # uncached sequence (fixtures)
                mats.append(torch.zeros((1, EMB_DIM), dtype=torch.float16))
                lens.append(1)
                present.append(0.0)
            loglen.append(math.log1p(len(seq)))
        else:                                       # PAZY rows without a match
            mats.append(torch.zeros((1, EMB_DIM), dtype=torch.float16))
            lens.append(1)
            present.append(0.0)
            loglen.append(0.0)
        p = r.get("polymer")
        polys.append(missing if p is None else vocab.get(str(p), unk))
    max_len = max(lens)
    n = len(rows)
    x = torch.zeros((n, max_len, EMB_DIM), dtype=torch.float16)
    mask = torch.zeros((n, max_len))
    for i, m in enumerate(mats):
        x[i, :lens[i]] = m
        mask[i, :lens[i]] = 1.0
    return (x, mask, torch.tensor(polys, dtype=torch.long),
            torch.tensor(present, dtype=torch.float32),
            torch.tensor(loglen, dtype=torch.float32))


def _forward_batch(net, batch, device, torch):
    x, mask, poly, present, loglen = batch
    return net(x.to(device).float(), mask.to(device), poly.to(device),
               present.to(device), loglen.to(device))


def _length_bucketed_batches(enc, n: int, generator, torch):
    """Shuffle, then group rows of similar length to keep padded batches dense."""
    lens = enc[1].sum(dim=1).tolist()
    perm = torch.randperm(n, generator=generator).tolist()
    perm.sort(key=lens.__getitem__)
    batches = [perm[i:i + BATCH] for i in range(0, n, BATCH)]
    if len(batches) > 1 and len(batches[-1]) < 2:
        batches[-2].extend(batches.pop())           # BatchNorm needs >= 2 rows
    order = torch.randperm(len(batches), generator=generator).tolist()
    return [batches[i] for i in order]


# ------------------------------------------------------------------ training
def _train_net(net, torch, enc, y, cfg, epochs, val=None, pair_groups=None,
               vocab=None, emb=None, seed: int = SEED):
    """One training run on encoded rows. val = (enc_val, y_val) enables early
    stopping; returns (best_state, best_epoch, best_val)."""
    device = _device()
    net = net.to(device)
    with torch.no_grad():                       # start at the label mean, not ~0
        net.output.bias.fill_(float(y.mean()))
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"])
    use_pairs = bool(cfg.get("use_pairs")) and pair_groups
    lam = float(cfg.get("pair_lambda", 0.25))
    n = y.shape[0]

    def eval_val(enc_val, y_val) -> float:
        net.eval()
        with torch.no_grad():
            losses = []
            for s in range(0, y_val.shape[0], 256):
                b = tuple(t[s:s + 256] for t in enc_val)
                pred = _forward_batch(net, b, device, torch)
                mse = ((pred - y_val[s:s + 256].to(device)) ** 2).mean().item()
                losses.append(mse if math.isfinite(mse) else 1e9)
        net.train()
        return float(np.mean(losses))

    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    best_state, best_val, best_epoch, bad, lr_bad = None, math.inf, 0, 0, 0
    net.train()
    for epoch in range(1, epochs + 1):
        for idx in _length_bucketed_batches(enc, n, g, torch):
            if len(idx) < 2:
                continue
            batch = tuple(t[idx] for t in enc)
            pred = _forward_batch(net, batch, device, torch)
            loss = ((pred - y[idx].to(device)) ** 2).mean()
            if use_pairs:
                pb = _pair_batch(pair_groups, vocab, emb, g, torch)
                if pb is not None:
                    (b_enc, ph, pref, w) = pb
                    pp = _forward_batch(net, b_enc, device, torch)      # (B,)
                    d = (pp[:, None] - ph.to(device)).abs()             # (B, 2)
                    dist_pref = d.gather(1, pref.to(device)[:, None]).squeeze(1)
                    dist_other = d.gather(1, (1 - pref).to(device)[:, None]).squeeze(1)
                    hinge = torch.relu(dist_pref - dist_other + PAIR_MARGIN)
                    loss = loss + lam * (hinge * w.to(device)).sum() / \
                        w.to(device).sum().clamp_min(1e-6)
            opt.zero_grad()
            if math.isfinite(float(loss.detach())):
                loss.backward()
                opt.step()
                # else: numerical blow-up - skip the step, keep the best state

        if val is None:
            continue
        val_mse = eval_val(*val)
        if val_mse < best_val - 1e-6:
            best_val, best_epoch, bad, lr_bad = val_mse, epoch, 0, 0
            best_state = {k: v.detach().cpu().clone()
                          for k, v in net.state_dict().items()}
        else:
            bad += 1
            lr_bad += 1
            if lr_bad >= LR_PATIENCE:
                for pg in opt.param_groups:
                    pg["lr"] *= 0.5
                lr_bad = 0
            if bad >= EARLY_PATIENCE:
                break

    if best_state is not None:
        net.load_state_dict(best_state)
    if device == "mps":
        torch.mps.empty_cache()
    return net, best_epoch, best_val


MAX_PAIR_ITEMS = 192        # cap items drawn per pair batch (one group may hold 2,000+)


def _pair_batch(pair_groups, vocab, emb, g, torch):
    """Encode a random batch of deduplicated pair groups: one group = one
    (sequence, polymer) unit carrying its (ph1, ph2, preferred, weight) items.
    Items are subsampled when groups are large, so a batch stays bounded."""
    if not pair_groups:
        return None
    idx = torch.randint(0, len(pair_groups), (min(PAIR_BATCH, len(pair_groups)),),
                        generator=g).tolist()
    rows, items, counts = [], [], []
    total = 0
    for i in idx:
        grp = pair_groups[i]
        its = grp["items"]
        if total + len(its) > MAX_PAIR_ITEMS:
            take = MAX_PAIR_ITEMS - total
            if take <= 0:
                break
            its = [its[j] for j in
                   torch.randperm(len(its), generator=g)[:take].tolist()]
        if not its:
            continue
        rows.append({"enzyme_sequence": grp["seq"], "polymer": grp["polymer"]})
        items.extend(its)
        counts.append(len(its))
        total += len(its)
    if not items:
        return None
    enc = _encode_rows(rows, vocab, emb)
    ph = torch.tensor([[it[0], it[1]] for it in items], dtype=torch.float32)
    pref = torch.tensor([int(it[2]) - 1 for it in items], dtype=torch.long)
    w = torch.tensor([float(it[3]) for it in items], dtype=torch.float32)
    # expand each group's encoded row to its items
    ar = torch.arange(len(rows)).repeat_interleave(torch.tensor(counts))
    batch = tuple(t.index_select(0, ar) for t in enc)
    return batch, ph, pref, w


def _fallback_top3(rows: list[dict[str, Any]]) -> list[float]:
    """Top-3 grid points by snapped training-label frequency (per polymer -> global)."""
    def snap(v):
        return float(GRID[int(np.argmin(np.abs(GRID - v)))])

    def counts_for(subset):
        c: dict[float, int] = {float(g): 0 for g in GRID}
        for r in subset:
            c[snap(float(r["best_ph"]))] += 1
        return [g for g, _ in sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[:3]]

    return counts_for(rows)


# ------------------------------------------------------------------ interface
def train(optimal_data: list[dict[str, Any]],
          pairwise_data: list[dict[str, Any]]) -> dict[str, Any]:
    torch, nn, RLATNet = _build_torch()
    emb = _load_embeddings()

    rows = [r for r in optimal_data if r.get("best_ph") is not None]
    fallback = _fallback_top3(rows)
    if len(rows) < 10:
        return {"net": None, "vocab": {}, "fallback": fallback, "config": None,
                "selection": []}

    vocab = {p: i for i, p in enumerate(sorted(
        {str(r["polymer"]) for r in rows if r.get("polymer") is not None}))}

    # deduplicated pair groups: one (sequence, polymer) unit per experiment family
    grp: dict[tuple[str, str], dict[str, Any]] = {}
    for r in pairwise_data:
        try:
            ph1, ph2 = float(r["ph_1"]), float(r["ph_2"])
            pref = int(r["preferred"])
        except (TypeError, ValueError, KeyError):
            continue
        if pref not in (1, 2):
            continue
        seq = r.get("enzyme_sequence") or ""
        key = (seq, str(r.get("polymer")))
        w = float(r.get("comparison_weight") or 1.0)
        g = grp.setdefault(key, {"seq": seq or None, "polymer": r.get("polymer"),
                                 "items": []})
        g["items"].append((ph1, ph2, pref, w))
    pair_groups = list(grp.values())

    # hold back whole TRAINING papers for early stopping + config selection
    papers = sorted({r["paper_id"] for r in rows})
    rng = np.random.default_rng(SEED)
    rng.shuffle(papers)
    n_cal = max(1, int(round(len(papers) * CAL_FRACTION)))
    cal_papers = set(papers[:n_cal])
    proper = [r for r in rows if r["paper_id"] not in cal_papers]
    cal = [r for r in rows if r["paper_id"] in cal_papers]
    if len(proper) < MIN_PROPER or not cal:
        proper, cal = rows, []

    selection = []
    if proper and cal:
        enc_p = _encode_rows(proper, vocab, emb)
        y_p = torch.tensor([float(r["best_ph"]) for r in proper], dtype=torch.float32)
        enc_c = _encode_rows(cal, vocab, emb)
        y_c = torch.tensor([float(r["best_ph"]) for r in cal], dtype=torch.float32)
        for cfg in CONFIGS:
            net = RLATNet(n_polymer=len(vocab) + 2, dropout=cfg["dropout"],
                          res_blocks=cfg["res_blocks"])
            net, best_epoch, best_val = _train_net(
                net, torch, enc_p, y_p, cfg, SEL_EPOCHS, val=(enc_c, y_c),
                pair_groups=pair_groups, vocab=vocab, emb=emb)
            selection.append({"config": cfg, "val_mse": round(best_val, 6),
                              "best_epoch": best_epoch})
        best = min(selection, key=lambda s: s["val_mse"])
    else:
        best = {"config": CONFIGS[0], "val_mse": None, "best_epoch": REFIT_MIN_EPOCHS}
    cfg = best["config"]

    # refit the selected configuration on ALL training rows, fixed epoch budget
    refit_epochs = max(REFIT_MIN_EPOCHS, int(best["best_epoch"] or REFIT_MIN_EPOCHS))
    enc_all = _encode_rows(rows, vocab, emb)
    y_all = torch.tensor([float(r["best_ph"]) for r in rows], dtype=torch.float32)
    net = RLATNet(n_polymer=len(vocab) + 2, dropout=cfg["dropout"],
                  res_blocks=cfg["res_blocks"])
    net, _, _ = _train_net(net, torch, enc_all, y_all, cfg, refit_epochs,
                           val=None, pair_groups=pair_groups, vocab=vocab, emb=emb)
    net = net.eval()
    if not bool(torch.isfinite(next(net.parameters())).all()):
        return {"net": None, "vocab": vocab, "fallback": fallback,
                "config": cfg, "selection": selection, "degenerate": True}

    return {"net": net, "vocab": vocab, "fallback": fallback, "config": cfg,
            "selection": selection, "refit_epochs": refit_epochs,
            "n_train_rows": len(rows), "n_pair_groups": len(pair_groups),
            "n_train_papers": len({r["paper_id"] for r in rows})}


def _predict_point(model: dict[str, Any], sample: dict[str, Any]) -> float:
    torch, _, _ = _build_torch()
    emb = _load_embeddings()
    net = model["net"]
    if net is None:
        raise ValueError("prior-only model")
    enc = _encode_rows([sample], model["vocab"], emb)
    device = _device()
    net = net.to(device).eval()
    with torch.no_grad():
        pred = _forward_batch(net, enc, device, torch)
    return float(pred[0].item())


def predict(model: dict[str, Any], sample: dict[str, Any]) -> list[float]:
    try:
        y = _predict_point(model, sample)
    except Exception:
        return list(model["fallback"])
    order = sorted(range(len(GRID)), key=lambda i: (abs(float(GRID[i]) - y),
                                                    float(GRID[i])))
    return [float(GRID[i]) for i in order[:3]]


def score_ph(model: dict[str, Any], sample: dict[str, Any], ph: float) -> float:
    """Gaussian plausibility of a pH under the predicted optimum (relative score).

    Consistent with the recommendations, which are the three grid points nearest the
    prediction: the same ordering, on the protocol's soft scale."""
    try:
        y = _predict_point(model, sample)
    except Exception:
        y = float(model["fallback"][0])
    return float(math.exp(-((float(ph) - y) ** 2) / (2.0 * SOFT_SIGMA ** 2)))
