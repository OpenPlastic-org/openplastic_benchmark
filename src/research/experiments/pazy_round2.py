"""PAZy-derived supervision kinds for the leakage-free inner-CV harness.

Phase 2 of the PAZy integration study. New supervision is derived ONLY from
`dataset/v1.0.1/pazy_assays.jsonl` (no benchmark labels are read):

- series optima   : same (protein_id, doi), >= 3 distinct assay temperatures with
                    numeric values under one (metric_type, unit); label = temperature
                    of the activity peak (mirrors the benchmark's own B_sweep labels).
- series pairs    : same series with >= 2 distinct temperatures; preference
                    (higher activity temperature) > (lower activity temperature).

Leakage controls (same rule as research round 1, now also inside inner CV):
- A PAZy item is usable in a fit only if its `doi_normalized` matches the DOI of a
  row of the CURRENT training partition (`make_ctx` receives inner-train rows in
  the harness, outer-train rows inside a submission's train()). Held-out papers'
  PAZy records are therefore excluded without the model ever seeing the fold
  structure.
- Attachment is paper-level: a PAZy item from paper P attaches to benchmark rows
  of paper P. The publisher's overlap policy already archived every PAZy assay
  sharing (DOI, polymer family) with OpenPlastic, so no same-(paper, family) cell
  exists; this is cross-family, same-paper evidence only.
- Weighting: series pairs enter the ordinal midpoint supervision with
  experiment_id = pazy_series_<protein>, so the per-experiment normalization caps
  each protein's total pairwise influence at PAIR_WEIGHT * PAZY_PAIR_SCALE.
  Pseudo-optima enter as extra label rows at PSEUDO_OPT_WEIGHT x the row's weight.

Registers: pazy_ord_pairs, pazy_ord_pseudo, pazy_ord_both, know_pazy_both.
Controls ordinal / know_ord_tail are re-run in the same session for identical
fold machinery.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.experiments import common as C
from research.experiments import variants as V
from research.experiments.common import CM

PSEUDO_OPT_WEIGHT = .2      # pseudo-optimum row weight (x the source row's weight)
PAZY_PAIR_SCALE = 1.0       # scales the ordinal midpoint weight of PAZy pairs

_PAZY_SERIES: tuple | None = None


def _norm(doi):
    return (doi or "").strip().lower()


def pazy_series():
    """Extract (optima, pairs) from pazy_assays.jsonl. Label-free by construction."""
    global _PAZY_SERIES
    if _PAZY_SERIES is not None:
        return _PAZY_SERIES
    path = Path(C.ROOT) / "data/dataset/v1.0.1/pazy_assays.jsonl"
    series = defaultdict(lambda: defaultdict(dict))   # protein -> doi -> (t,mt,u)->[v]
    for line in open(path):
        r = json.loads(line)
        t = r["data"]["assay"]["conditions"].get("temperature_c")
        if t is None:
            continue
        pid = r["data"]["protein_reference"]["protein_id"]
        doi = _norm(r.get("doi_normalized"))
        for m in r["data"]["assay"].get("measurements", []):
            v = m.get("value")
            if isinstance(v, (int, float)):
                key = (float(t), str(m.get("metric_type")), str(m.get("unit")))
                series[pid][doi].setdefault(key, []).append(float(v))
    optima, pairs = [], []
    for pid, dois in series.items():
        for doi, cells in dois.items():
            pts = {k[0]: (sum(vs) / len(vs), k[1], k[2]) for k, vs in cells.items()}
            by_mu = defaultdict(list)
            for t, (v, mt, u) in pts.items():
                by_mu[(mt, u)].append(t)
            best_mu = max(by_mu, key=lambda k: len(by_mu[k]))
            ts = sorted(by_mu[best_mu])
            tv = {t: pts[t][0] for t in ts}
            if len(ts) >= 3:
                optima.append({"protein_id": pid, "doi": doi, "t_star": float(
                    max(ts, key=lambda t: tv[t])), "n_temps": len(ts)})
            if len(ts) >= 2:
                for i, a in enumerate(ts):
                    for b in ts[i + 1:]:
                        if tv[a] != tv[b]:
                            hi, lo = (a, b) if tv[a] > tv[b] else (b, a)
                            pairs.append({"protein_id": pid, "doi": doi,
                                          "t_hi": float(hi), "t_lo": float(lo)})
    _PAZY_SERIES = (optima, pairs)
    return _PAZY_SERIES


def _pazy_sup_ctx(rows, pairs):
    """PAZy supervision restricted to papers of the current (inner-)train rows."""
    ctx = V._pazy_ctx(rows, pairs)
    allowed = {_norm(r.get("doi")) for r in rows}
    allowed.discard("")
    optima, prefs = pazy_series()
    ctx["pazy_optima"] = [o for o in optima if o["doi"] in allowed]
    ctx["pazy_prefs"] = [p for p in prefs if p["doi"] in allowed]
    return ctx


def _pazy_pair_records(ctx, rows):
    """Synthetic pair records: PAZy preferences attached to same-paper rows."""
    out = []
    for p in ctx.get("pazy_prefs", []):
        for r in rows:
            if _norm(r.get("doi")) == p["doi"]:
                q = dict(r)
                q["temperature_1"] = p["t_hi"]
                q["temperature_2"] = p["t_lo"]
                q["preferred"] = 1
                q["experiment_id"] = f"pazy_series_{p['protein_id']}"
                q["paper_id"] = r.get("paper_id")
                out.append(q)
    return out


def _pazy_pseudo_aug(ctx, rows, X, y, w):
    """Pseudo-optimum label rows: PAZy series peaks attached to same-paper rows."""
    by_doi = defaultdict(list)
    for i, r in enumerate(rows):
        by_doi[_norm(r.get("doi"))].append(i)
    Xp, yp, wp = [], [], []
    for o in ctx.get("pazy_optima", []):
        for i in by_doi.get(o["doi"], []):
            Xp.append(X[i])
            yp.append(float(o["t_star"]))
            wp.append(PSEUDO_OPT_WEIGHT * float(w[i]))
    if not Xp:
        return X, y, w, 0
    return (np.vstack([X, np.array(Xp)]),
            np.concatenate([y, np.array(yp, float)]),
            np.concatenate([w, np.array(wp, float)]), len(Xp))


def _ordinal_pazy_fit(ctx, rows, feats, X, y, g, w,
                      use_pairs=True, use_pseudo=True, num_leaves=12):
    pairs_ext = list(ctx["pairs"])
    if use_pairs:
        pairs_ext += _pazy_pair_records(ctx, rows)
    X2, y2, w2 = X, y, w
    if use_pseudo:
        X2, y2, w2, _ = _pazy_pseudo_aug(ctx, rows, X, y, w)
    sub = dict(ctx, pairs=pairs_ext)
    return V._ordinal_fit(sub, rows, feats, X2, y2, g, w2,
                          pair_weight=V.PAIR_WEIGHT * PAZY_PAIR_SCALE,
                          num_leaves=num_leaves)


def _know_pazy(use_pairs=True, use_pseudo=True):
    """know_ord_tail machinery (knowledge frame + tail weights) + PAZy supervision."""
    def fit(ctx, rows, feats, X, y, g, w):
        aug = V._aug_frame(C.dense_frame(feats))
        enc2 = C.Encoder(aug).fit(aug)
        w2 = V._weights_tail(y, .7)
        sub = dict(ctx, enc=enc2, columns=list(aug.columns))
        model = _ordinal_pazy_fit(sub, rows, feats, enc2.transform(aug), y, g, w2,
                                  use_pairs=use_pairs, use_pseudo=use_pseudo)
        model["enc2"] = enc2
        return model

    def dist(model, rows, feats, X):
        aug = V._aug_frame(C.dense_frame(feats))
        return V._ordinal_dist(model, rows, feats, model["enc2"].transform(aug))
    return {"make_ctx": _pazy_sup_ctx, "fit": fit, "dist": dist}


def register():
    V.KINDS.update({
        "pazy_ord_pairs": {"make_ctx": _pazy_sup_ctx,
                           "fit": lambda *a, **k: _ordinal_pazy_fit(
                               *a, use_pairs=True, use_pseudo=False, **k),
                           "dist": V._ordinal_dist},
        "pazy_ord_pseudo": {"make_ctx": _pazy_sup_ctx,
                            "fit": lambda *a, **k: _ordinal_pazy_fit(
                                *a, use_pairs=False, use_pseudo=True, **k),
                            "dist": V._ordinal_dist},
        "pazy_ord_both": {"make_ctx": _pazy_sup_ctx,
                          "fit": lambda *a, **k: _ordinal_pazy_fit(
                              *a, use_pairs=True, use_pseudo=True, **k),
                          "dist": V._ordinal_dist},
        "know_pazy_both": _know_pazy(use_pairs=True, use_pseudo=True),
    })


register()
