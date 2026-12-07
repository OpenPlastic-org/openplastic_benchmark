"""Run model families through the leakage-free inner-CV harness.

    python src/research/experiments/run.py --kinds boost15,ordinal,bt_curve --workers 3
    python src/research/experiments/run.py --kinds all --folds 3        # quick pass
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.experiments import common as C
from research.experiments import variants as V
from research.experiments import pazy_round2 as _pazy_registry  # noqa: F401  registers PAZy kinds into V.KINDS


def one_job(args):
    kind, rep, fold, test_papers = args
    spec = V.KINDS[kind]
    t0 = time.perf_counter()
    try:
        utils, metrics = C.run_variant([(rep, fold, test_papers)], kind, spec)
    except Exception as exc:                      # one bad kind must not kill the sweep
        print(f"  [FAIL] {kind} rep {rep} fold {fold}: {type(exc).__name__}: {exc}",
              flush=True)
        return kind, float("nan"), None, time.perf_counter() - t0
    return kind, utils[0], metrics[0], time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kinds", default="boost15,ordinal,bt_curve")
    ap.add_argument("--folds", type=int, default=0, help="only the first N outer folds")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", default=None, help="write the summary table as JSON")
    ap.add_argument("--joblib", type=int, default=1, help="threads per worker")
    args = ap.parse_args()

    kinds = list(V.KINDS) if args.kinds == "all" else args.kinds.split(",")
    unknown = [k for k in kinds if k not in V.KINDS]
    if unknown:
        raise SystemExit(f"unknown kinds: {unknown}")
    folds = C.outer_folds_all()
    if args.folds:
        folds = folds[:args.folds]

    jobs = [(k, rep, fold, test) for k in kinds
            for rep, fold, test in folds]
    print(f"{len(jobs)} jobs: {len(kinds)} kinds x {len(folds)} folds, "
          f"{args.workers} workers", flush=True)

    from joblib import Parallel, delayed
    import lightgbm
    lightgbm.basic._LIB  # touch early in parent so workers inherit the loaded dylib

    results = {}
    t0 = time.perf_counter()
    out = Parallel(n_jobs=args.workers, backend="loky", verbose=0)(
        delayed(one_job)(j) for j in jobs)
    for kind, u, m, dt in out:
        results.setdefault(kind, []).append((u, m, dt))

    print(f"\n{'kind':<16} {'inner score':>12} {'micro top1/3':>14} "
          f"{'macro top1/3':>14} {'MAE':>6} {'s/fold':>7}")
    order = sorted(results, key=lambda k: -np.nanmean([u for u, _, _ in results[k]]))
    for kind in order:
        rows = results[kind]
        us = np.array([u for u, _, _ in rows]) * 100
        us_ok = us[np.isfinite(us)]
        if len(us_ok) == 0:
            print(f"{kind:<16} FAILED on all folds")
            continue
        m1 = np.nanmean([m["micro_top1"] if m else np.nan for _, m, _ in rows])
        m3 = np.nanmean([m["micro_top3"] if m else np.nan for _, m, _ in rows])
        M1 = np.nanmean([m["macro_top1"] if m else np.nan for _, m, _ in rows])
        M3 = np.nanmean([m["macro_top3"] if m else np.nan for _, m, _ in rows])
        mae = np.nanmean([m["top1_mae"] if m else np.nan for _, m, _ in rows])
        dt = np.nanmean([d for _, _, d in rows])
        print(f"{kind:<16} {us_ok.mean():>7.2f} ± {us_ok.std():<4.2f} "
              f"{m1:>6.3f}/{m3:.3f} {M1:>6.3f}/{M3:.3f} {mae:>6.2f} {dt:>7.1f}"
              + (f"  ({len(us)-len(us_ok)} failed)" if len(us_ok) < len(us) else ""))
    print(f"\ntotal wall: {time.perf_counter()-t0:.0f}s")
    if args.out:
        import json
        payload = {k: {"inner_utilities": [u for u, _, _ in results[k]],
                       "metrics": [m for _, m, _ in results[k]],
                       "seconds_per_fold": [d for _, _, d in results[k]]}
                   for k in results}
        Path(args.out).write_text(json.dumps(payload, indent=1))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
