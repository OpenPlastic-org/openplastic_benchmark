"""Simulate v3 policy machinery inside the leakage-free harness.

For each outer fold: paper-grouped inner CV fits every candidate kind, pools the
out-of-fold mask distributions, then optimizes the recommendation policy on inner
OOF data only:

  1. greedy forward ensemble (v1/v2 behaviour),
  2. + coordinate ascent on continuous mixture weights,
  3. + per-macro-group mixture overrides -- selected on inner OOF true groups but
     *evaluated with predicted-group routing*, because at prediction time the group
     is unknown and must itself be estimated from the global mixture,
  4. + sharpening exponent selected from a small grid.

Outer test labels are never read.

    .venv/bin/python src/research/experiments/mixture_sim.py --kinds a,b,c --workers 3
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.experiments import common as C
from research.experiments import variants as V
from research.experiments import pazy_round2 as _pazy_registry  # noqa: F401  registers PAZy kinds into V.KINDS
from research.experiments.common import CM


def _group_of(y):
    return np.digitize(y, [30., 50., 70.], right=True)


def _pred_groups(p):
    """Predicted macro group from a mask distribution (no label access)."""
    grid = p @ CM.COVER                                   # (n, 8) grid mass
    gm = np.stack([grid[:, 0:2].sum(1), grid[:, 2:4].sum(1),
                   grid[:, 4:6].sum(1), grid[:, 6:8].sum(1)], axis=1)
    return gm.argmax(1)


def _apply(w, overrides, preds, groups):
    """Per-row weight matrix with group overrides routed by `groups`."""
    n = preds[0].shape[0]
    W = np.tile(w, (n, 1))
    for gi, ci in overrides.items():
        rows = np.flatnonzero(groups == gi)
        if len(rows):
            W[rows] = 0.0
            W[rows, ci] = 1.0
    mix = np.einsum("rk,krm->rm", W, np.stack(preds))
    return mix / np.maximum(mix.sum(axis=1, keepdims=True), 1e-20)


def _util(p, y):
    return CM.utility(y, p)


def _greedy(preds, y, steps=6):
    chosen, combined, best = [], np.zeros_like(preds[0]), -1.0
    for _ in range(steps):
        scores = [_util((combined + p) / (len(chosen) + 1), y) for p in preds]
        winner = int(np.argmax(scores))
        if scores[winner] < best + 1e-5:
            break
        best, chosen = scores[winner], chosen + [winner]
        combined = combined + preds[winner]
    w = np.zeros(len(preds))
    for i, c in Counter(chosen).items():
        w[i] = c / len(chosen)
    return w, best


def _mix_util(w, preds, y, overrides=None, groups=None):
    return _util(_apply(w, overrides or {}, preds,
                        groups if groups is not None else np.zeros(len(y), int)), y)


def _weight_ascent(w, preds, y, deltas=(-.2, -.1, -.05, .05, .1, .2)):
    w = w.copy()
    best = _mix_util(w, preds, y)
    for _ in range(8):
        improved = False
        for i in range(len(preds)):
            for d in deltas:
                w2 = w.copy()
                w2[i] = max(w2[i] + d, 0.0)
                if w2.sum() <= 1e-9:
                    continue
                u = _mix_util(w2, preds, y)
                if u > best + 1e-6:
                    best, w, improved = u, w2, True
        if not improved:
            break
    return w / max(w.sum(), 1e-9), best


def _group_select(w, preds, y, min_rows=40):
    """Pick per-group overrides on inner OOF TRUE groups (train-time signal)."""
    overrides = {}
    groups = _group_of(y)
    base = _mix_util(w, preds, y, overrides, groups)
    for gi in range(4):
        rows_g = np.flatnonzero(groups == gi)
        if len(rows_g) < min_rows:
            continue
        best_local, best_i = base, None
        for i in range(len(preds)):
            u = _mix_util(w, preds, y, {**overrides, gi: i}, groups)
            if u > best_local + 1e-6:
                best_local, best_i = u, i
        if best_i is not None:
            overrides[int(gi)] = best_i
            base = best_local
    return overrides


def _sharpen_select(w, overrides, preds, y, alphas=(1.0, 1.25, 1.5, 2.0)):
    pg = _pred_groups(_apply(w, {}, preds, np.zeros(len(y), int)))
    best_u, best_a = _util(_apply(w, overrides, preds, pg), y), 1.0
    for a in alphas:
        if a == 1.0:
            continue
        mix = _apply(w, overrides, preds, pg)

        def post(p):
            q = np.clip(p, 1e-12, None) ** a
            return q / q.sum(axis=1, keepdims=True)
        u = _util(post(mix), y)
        if u > best_u + 1e-6:
            best_u, best_a = u, a
    return best_a, best_u


def run_mixture_fold(rep, fold, test_papers, candidates, inner_splits=3):
    d, _ = C.data()
    train_opt, _test = C.partition(d.optimal, test_papers)     # test rows never used
    train_pair, _ = C.partition(d.pairs, test_papers)
    rows = [r.raw for r in train_opt if r.get("best_temperature") is not None]
    pairs = [r.raw for r in train_pair]
    y = np.array([r["best_temperature"] for r in rows], float)
    g = np.array([r["paper_id"] for r in rows])
    w = CM.weights(y)
    feats = C.featurise(rows)
    frame = C.dense_frame(feats)
    enc = C.Encoder(frame).fit(frame)
    X_all = enc.transform(frame)
    predictions = [np.zeros((len(rows), len(CM.MASKS))) for _ in candidates]
    for tr, va in C.inner_folds(g, n_splits=inner_splits):
        held = set(g[va])
        tr_rows = [rows[i] for i in tr]
        tr_pairs = [p for p in pairs if p["paper_id"] not in held]
        ctxs = {}
        for ci, (kind, _bw) in enumerate(candidates):
            spec = V.KINDS[kind]
            key = id(spec["make_ctx"])
            if key not in ctxs:
                ctxs[key] = spec["make_ctx"](tr_rows, tr_pairs)
                ctxs[key]["enc"] = enc
            model = spec["fit"](ctxs[key], tr_rows, [feats[i] for i in tr], X_all[tr],
                                y[tr], g[tr], w[tr])
            predictions[ci][va] = spec["dist"](model, [rows[i] for i in va],
                                               [feats[i] for i in va], X_all[va])
    w0, u_greedy = _greedy(predictions, y)
    w1, u_weights = _weight_ascent(w0, predictions, y)
    overrides = _group_select(w1, predictions, y)
    true_g = _group_of(y)
    u_groups_true = _mix_util(w1, predictions, y, overrides, true_g)   # optimistic bound
    pred_g = _pred_groups(_apply(w1, {}, predictions, true_g))
    u_groups_pred = _mix_util(w1, predictions, y, overrides, pred_g)   # honest estimate
    alpha, u_sharp = _sharpen_select(w1, overrides, predictions, y)
    mix_desc = [(candidates[i][0], round(float(x), 3)) for i, x in enumerate(w1) if x > 1e-6]
    return (u_greedy, u_weights, u_groups_true, u_groups_pred, u_sharp, alpha,
            mix_desc, overrides)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kinds", required=True)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--folds", type=int, default=0)
    ap.add_argument("--reg-bandwidths", default="4,8,12")
    ap.add_argument("--inner-splits", type=int, default=3,
                    help="paper-grouped inner folds used for policy selection")
    args = ap.parse_args()

    kinds = args.kinds.split(",")
    bws = [float(b) for b in args.reg_bandwidths.split(",")]
    candidates = [(k, b) for k in kinds
                  for b in (bws if k.startswith("reg") else [None])]
    folds = C.outer_folds_all()
    if args.folds:
        folds = folds[:args.folds]
    print(f"mixture sim v3: {len(candidates)} candidates over {len(folds)} folds", flush=True)

    from joblib import Parallel, delayed
    t0 = time.perf_counter()
    out = Parallel(n_jobs=args.workers, backend="loky")(
        delayed(run_mixture_fold)(rep, fold, test, candidates, args.inner_splits)
        for rep, fold, test in folds)
    stages = np.array([[s[0], s[1], s[2], s[3], s[4]] for s in out]) * 100
    print(f"\ncandidates: {[k for k, _ in candidates]}")
    print(f"{'fold':<14} {'greedy':>7} {'+weights':>9} {'+grp(true)':>10} "
          f"{'+grp(pred)':>10} {'+sharp':>7}")
    for (rep, fold, _), row in zip(folds, stages):
        print(f"rep{rep} fold{fold:<8} {row[0]:>7.2f} {row[1]:>9.2f} {row[2]:>10.2f} "
              f"{row[3]:>10.2f} {row[4]:>7.2f}")
    print(f"\nMEAN: greedy {stages[:, 0].mean():.2f} | +weights {stages[:, 1].mean():.2f} "
          f"| +groups(true) {stages[:, 2].mean():.2f} | +groups(pred) {stages[:, 3].mean():.2f} "
          f"| +sharpen {stages[:, 4].mean():.2f}")
    print("(v2 sim 59.64 -> v2 official 60.29; v1 official 59.51)")
    print("alphas:", Counter(s[5] for s in out))
    print("overrides used:", Counter(k for s in out for _, k in s[7].items()))
    print("example mixes:", [s[6] for s in out[:4]])
    print(f"wall: {time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    main()
