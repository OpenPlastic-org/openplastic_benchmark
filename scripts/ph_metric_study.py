"""Protocol study: alternative metrics for the optimal-pH task (ph_v0.2 -> candidate).

Methodological comparison ONLY — trains nothing, changes nothing. Every system is
evaluated on the SAME stored out-of-fold cross-paper predictions already produced by
the official 3x5 protocol (results/ph/v0.1.0/models/*.json), so metric differences
reflect the metric, not the split. Two simulated constant-pH predictors are added on
the identical rows. A temperature annex recomputes the same metric families on the
stored temperature predictions (results/v1.0.1/models/*.json) without retraining,
purely to document transfer; the temperature protocol is not touched.

Outputs (under --out-dir, default src/research/ph_benchmark/metric_study/):
  ph_metric_study.json        full machine-readable results
  ph_metric_study_tables.md   auto-generated tables used by the report

    python scripts/ph_metric_study.py [--n-boot 2000] [--out-dir DIR]
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmark.ph_task import load_ph_config                     # noqa: E402
from benchmark.ph_soft_metrics import (                          # noqa: E402
    activity_retention,
    experiment_balanced_pairwise,
    group_macro_soft,
    hard_topk_exact,
    hard_topk_tol,
    mae,
    median_absolute_error,
    micro_soft,
    paper_clustered_bootstrap,
    paper_macro_soft,
    r2,
    rmse,
    soft_topk,
    spearman,
    kendall_tau,
)

SIGMAS = (0.25, 0.5, 0.75, 1.0)
TOLS = (0.25, 0.5, 0.75, 1.0)
CANDIDATE_WEIGHTS = {"micro_soft": 0.40, "paper_macro_soft": 0.30,
                     "soft_top3": 0.20, "pairwise": 0.10}
TEMP_SIGMAS = (2.5, 5.0, 7.5)   # pH sigmas scaled by the 10x coarser grid step
ERR_BUCKETS = [(0.0, 0.0), (0.0, 0.25), (0.25, 0.5), (0.5, 0.75),
               (0.75, 1.0), (1.0, 1.5), (1.5, 99.0)]


# --------------------------------------------------------------------------- data
def load_ph_rows() -> tuple[dict[str, dict], dict[str, dict], list[dict], dict[str, tuple]]:
    """record_id -> meta, experiment_id -> curve, pairs, per-model stored predictions."""
    meta: dict[str, dict] = {}
    for line in open(ROOT / "data/dataset/ph/v0.1.0/optimal_ph.jsonl"):
        r = json.loads(line)
        meta[r["id"]] = {"experiment_id": r.get("experiment_id"),
                         "polymer": r.get("polymer"), "label_source": r.get("label_source")}
    curves: dict[str, tuple[list[float], list[float]]] = {}
    series = json.load(open(ROOT / "data/dataset/pazy_openplastic_candidate/ph_series_labels.json"))
    for o in series["series_optima"]:
        pv = o["provenance"]
        phs, vals = pv.get("experiment_ph_values"), pv.get("experiment_mean_values")
        if phs and vals and len(phs) == len(vals) and len(phs) >= 2:
            curves[o["experiment_id"]] = ([float(p) for p in phs], [float(v) for v in vals])
    pairs = [json.loads(l) for l in open(ROOT / "data/dataset/ph/v0.1.0/ph_pairs.jsonl")]
    preds: dict[str, list[dict]] = {}
    for f in (ROOT / "results/ph/v0.1.0/models").glob("*.json"):
        preds[f.stem] = json.loads(f.read_text())["predictions"]
    return meta, curves, pairs, preds


def group_of_fn(cfg) -> Callable[[float], str | None]:
    bounds = sorted(((float(g["min"]), float(g["max"]), g["name"]) for g in cfg["macro_groups"]))
    def group_of(y: float) -> str | None:
        for lo, hi, name in bounds:
            if lo < y <= hi:
                return name
        return None
    return group_of


def make_rows(stored: list[dict], meta: dict[str, dict], group_of) -> list[dict]:
    """Stored prediction rows -> study rows with paper/group/experiment attached."""
    rows = []
    for p in stored:
        m = meta[p["id"]]
        rows.append({"id": p["id"], "repeat": p["repeat"], "paper_id": p["paper_id"],
                     "y_true": float(p["y_true"]), "pred": [float(v) for v in p["pred"]],
                     "group": group_of(float(p["y_true"])), "experiment_id": m["experiment_id"],
                     "polymer": m["polymer"], "label_source": m["label_source"]})
    return rows


def constant_rows(template: list[dict], triple: list[float], group_of) -> list[dict]:
    rows = []
    for p in template:
        rows.append({**p, "pred": list(triple)})
    return rows


# ------------------------------------------------------------------------- metrics
def metric_battery(rows: list[dict], pairs: list[dict], curves, group_of,
                   sigmas=SIGMAS, tols=TOLS) -> dict[str, Any]:
    """All metric families on one row set. Rows carry pred/y_true/paper_id/group/exp."""
    top1 = [r["pred"][0] for r in rows]
    ys = [r["y_true"] for r in rows]
    out: dict[str, Any] = {
        "n_rows": len(rows),
        "top1_mae": mae(top1, ys),
        "top1_rmse": rmse(top1, ys),
        "top1_median_ae": median_absolute_error(top1, ys),
        "top1_r2": r2(top1, ys),
    }
    for k in (1, 2, 3):
        out[f"exact_top{k}"] = sum(hard_topk_exact(r["pred"], r["y_true"], k)
                                   for r in rows) / len(rows)
        out[f"tol{0.5}_top{k}"] = sum(hard_topk_tol(r["pred"], r["y_true"], 0.5, k)
                                      for r in rows) / len(rows)
    for tol in tols:
        out[f"tol{tol}_top1"] = sum(hard_topk_tol(r["pred"], r["y_true"], tol, 1)
                                    for r in rows) / len(rows)
    for s in sigmas:
        out[f"micro_soft_s{s}"] = micro_soft(rows, s, 1)
        out[f"paper_macro_soft_s{s}"] = paper_macro_soft(rows, s, 1)
        out[f"group_macro_soft_s{s}"] = group_macro_soft(rows, s, group_of, 1)
        out[f"soft_top3_s{s}"] = micro_soft(rows, s, 3)
    # experiment-balanced pairwise (per repeat the same experiments, repeat predictions)
    pred_of = {}
    for r in rows:
        if r["experiment_id"]:
            pred_of[r["experiment_id"]] = r["pred"]
    out["pairwise"] = experiment_balanced_pairwise(pairs, lambda p: pred_of.get(p["experiment_id"]))
    # activity retention on measured curves (top-1 snapped to nearest measured pH)
    rets = []
    for r in rows:
        curve = curves.get(r["experiment_id"]) if r["experiment_id"] else None
        if curve:
            res = activity_retention(r["pred"][0], curve[0], curve[1])
            if res:
                rets.append(res)
    out["retention"] = ({
        "mean_retention": statistics.mean(x["retention"] for x in rets),
        "median_retention": statistics.median(x["retention"] for x in rets),
        "mean_normalized_regret": statistics.mean(1.0 - x["retention"] for x in rets),
        "zero_regret_share": sum(1 for x in rets if x["retention"] >= 0.999) / len(rets),
        "n_curves": len(rets),
    } if rets else {"n_curves": 0})
    # error-bucket profile of the top-1 recommendation
    buckets = []
    for lo, hi in ERR_BUCKETS:
        sel = [r for r in rows if lo < abs(r["pred"][0] - r["y_true"]) <= hi or (lo == 0.0 and hi == 0.0 and r["pred"][0] == r["y_true"])]
        if sel:
            buckets.append({
                "abs_err": "0" if lo == hi == 0 else f"({lo}, {hi}]",
                "share": len(sel) / len(rows),
                "soft_s0.25": statistics.mean(soft_topk([r["pred"][0]], r["y_true"], 0.25) for r in sel),
                "soft_s0.5": statistics.mean(soft_topk([r["pred"][0]], r["y_true"], 0.5) for r in sel),
                "soft_s0.75": statistics.mean(soft_topk([r["pred"][0]], r["y_true"], 0.75) for r in sel),
                "tol0.5_hit": statistics.mean(hard_topk_tol([r["pred"][0]], r["y_true"], 0.5) for r in sel),
            })
    out["error_buckets"] = buckets
    return out


def candidate_composite(micro: float, paper_macro: float, soft3: float,
                        pairwise: float | None, coverage: float | None) -> dict[str, Any]:
    """The section-4 candidate blend; pairwise None (no coverage) -> term dropped and
    renormalised, reported transparently."""
    w = CANDIDATE_WEIGHTS
    parts = {"micro_soft": micro, "paper_macro_soft": paper_macro, "soft_top3": soft3}
    used = dict(w)
    if pairwise is None:
        used["pairwise"] = 0.0
    else:
        parts["pairwise"] = pairwise
    total_w = sum(used.values())
    score = 100.0 * sum(used[k] * parts[k] for k in parts) / total_w
    return {"score": score, "pairwise_used": pairwise is not None,
            "pairwise_coverage": coverage, "weights_used": used}


def composite_stat_factory(rows: list[dict], pairs: list[dict], sigma: float
                           ) -> Callable[[list], float]:
    """Composite over an arbitrary (e.g. bootstrapped) row subset.

    Pairwise inside the bootstrap treats each present (experiment, repeat) as one unit;
    pairs are filtered to sampled experiments. Documented approximation: the point
    estimate in the main tables averages per-repeat pairwise instead.
    """
    pairs_by_exp: dict[str, list[dict]] = defaultdict(list)
    for p in pairs:
        pairs_by_exp[p["experiment_id"]].append(p)

    def stat(sample: list) -> float:
        s = (0.40 * micro_soft(sample, sigma, 1)
             + 0.30 * paper_macro_soft(sample, sigma, 1)
             + 0.20 * micro_soft(sample, sigma, 3))
        by_exp_rep: dict[tuple, list[dict]] = {}
        for r in sample:
            if r["experiment_id"] and r["experiment_id"] in pairs_by_exp:
                by_exp_rep.setdefault((r["experiment_id"], r["repeat"]), r)
        accs = []
        for (exp, _), r in by_exp_rep.items():
            num = den = 0.0
            for p in pairs_by_exp[exp]:
                pref = None
                pl = [float(v) for v in r["pred"]]
                a, b = float(p["ph_1"]), float(p["ph_2"])
                ra = pl.index(a) if a in pl else None
                rb = pl.index(b) if b in pl else None
                if ra is not None and rb is not None:
                    pref = 1 if ra < rb else -1
                elif ra is not None:
                    pref = 1
                elif rb is not None:
                    pref = -1
                if pref is None:
                    continue
                w = float(p.get("comparison_weight") or 1.0)
                den += w
                if (pref > 0) == (int(p["preferred"]) == 1):
                    num += w
            if den > 0:
                accs.append(num / den)
        if accs:
            s += 0.10 * (sum(accs) / len(accs))
            total_w = 1.0
        else:
            total_w = 0.90
        return 100.0 * s / total_w
    return stat


# ----------------------------------------------------------------------- analyses
def rank_systems(values: dict[str, float], higher_is_better: bool) -> list[str]:
    return [s for s, _ in sorted(values.items(),
                                 key=lambda kv: kv[1], reverse=higher_is_better)]


def kendall_between_rankings(r1: list[str], r2: list[str]) -> float:
    pos2 = {s: i for i, s in enumerate(r2)}
    a = [pos2[s] for s in r1]
    return kendall_tau(a, list(range(len(a)))) or 0.0


def paired_composite_bootstrap(systems_rows: dict[str, list[dict]], pairs: list[dict],
                               sigma: float, n_boot: int, seed: int) -> dict[str, Any]:
    """Resample papers once; score every system on the same draws (paired deltas)."""
    by_paper: dict[str, dict[str, list]] = defaultdict(dict)
    for name, rows in systems_rows.items():
        for r in rows:
            by_paper[r["paper_id"]].setdefault(name, []).append(r)
    papers = sorted(by_paper)
    stats_f = {name: composite_stat_factory(rows, pairs, sigma)
               for name, rows in systems_rows.items()}
    rng = random.Random(seed)
    points = {name: stats_f[name](rows) for name, rows in systems_rows.items()}
    draws = {name: [] for name in systems_rows}
    for _ in range(n_boot):
        draw = [papers[rng.randrange(len(papers))] for _ in papers]
        for name in systems_rows:
            sample = [r for p in draw for r in by_paper[p][name]]
            draws[name].append(stats_f[name](sample))
    deltas = {}
    names = sorted(systems_rows)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            d = [x - y for x, y in zip(draws[a], draws[b])]
            d.sort()
            deltas[f"{a} - {b}"] = {
                "delta_point": points[a] - points[b],
                "ci_low": d[int(0.025 * len(d))],
                "ci_high": d[math.ceil(0.975 * len(d)) - 1],
                "p_delta_positive": sum(1 for x in d if x > 0) / len(d),
            }
    cis = {name: {
        "point": points[name],
        "ci_low": sorted(draws[name])[int(0.025 * n_boot)],
        "ci_high": sorted(draws[name])[math.ceil(0.975 * n_boot) - 1],
    } for name in names}
    return {"sigma": sigma, "n_boot": n_boot, "seed": seed, "n_papers": len(papers),
            "per_system_ci": cis, "paired_deltas": deltas}


def resolution_perturbation(rows: list[dict], pairs: list[dict], curves, group_of,
                            sigma: float) -> dict[str, Any]:
    """Metric response when every recommendation shifts by a fixed offset.

    A +0.25 shift simulates the finest step a 0.25-resolution candidate grid adds;
    it is deliberately label-blind (no peeking): the SAME move is applied everywhere.
    """
    out = {}
    for label, off in (("base", 0.0), ("shift+0.25", 0.25), ("shift-0.25", -0.25),
                       ("shift+0.5", 0.5)):
        shifted = [{**r, "pred": [v + off for v in r["pred"]]} for r in rows]
        b = metric_battery(shifted, pairs, curves, group_of, sigmas=(sigma,), tols=(0.25, 0.5, 0.75))
        out[label] = {
            "exact_top1": b["exact_top1"],
            "tol0.25_top1": b["tol0.25_top1"],
            "tol0.5_top1": b["tol0.5_top1"],
            "tol0.75_top1": b["tol0.75_top1"],
            f"micro_soft_s{sigma}": b[f"micro_soft_s{sigma}"],
            "top1_mae": b["top1_mae"],
        }
    return out


def dominant_paper_analysis(systems_rows: dict[str, list[dict]], pairs: list[dict],
                            sigma: float) -> dict[str, Any]:
    pooled = list(next(iter(systems_rows.values())))
    counts = Counter(r["paper_id"] for r in pooled)
    n = len(pooled)
    top5 = counts.most_common(5)
    biggest = top5[0][0]
    stats_f = {name: composite_stat_factory(rows, pairs, sigma)
               for name, rows in systems_rows.items()}
    loo = {}
    for name, rows in systems_rows.items():
        full = stats_f[name](rows)
        without = stats_f[name]([r for r in rows if r["paper_id"] != biggest])
        loo[name] = {"full": full, "without_largest_paper": without,
                     "delta": without - full}
    return {"sigma": sigma, "n_papers": len(counts), "n_rows": n,
            "largest_paper": biggest, "largest_share": top5[0][1] / n,
            "top5_papers": [{"paper_id": p, "n": c, "share": c / n} for p, c in top5],
            "leave_largest_paper_out": loo}


def per_group_table(systems_rows: dict[str, list[dict]], sigma: float) -> list[dict]:
    rows = next(iter(systems_rows.values()))
    groups = sorted({r["group"] for r in rows if r["group"]})
    out = []
    for g in groups:
        sel = {name: [r for r in rows if r["group"] == g] for name, rows in systems_rows.items()}
        entry = {"group": g, "n_rows": len(next(iter(sel.values())))}
        for name, s in sel.items():
            entry[name] = micro_soft(s, sigma, 1)
        out.append(entry)
    return out


def temperature_annex(n_boot: int) -> dict[str, Any]:
    """Same metric families on stored temperature out-of-fold predictions."""
    files = sorted((ROOT / "results/v1.0.1/models").glob("*.json"))
    cfg_tols = (2.5, 5.0, 7.5, 10.0)
    out = {}
    rows_all = {}
    for f in files:
        stored = json.loads(f.read_text())["predictions"]
        rows = [{"id": p["id"], "repeat": p["repeat"], "paper_id": p["paper_id"],
                 "y_true": float(p["y_true"]), "pred": [float(v) for v in p["pred"]],
                 "group": None, "experiment_id": None, "polymer": p.get("polymer"),
                 "label_source": p.get("label_source")} for p in stored]
        rows_all[f.stem] = rows
    for name, rows in rows_all.items():
        top1 = [r["pred"][0] for r in rows]
        ys = [r["y_true"] for r in rows]
        entry = {
            "n_rows": len(rows),
            "top1_mae": mae(top1, ys),
            "top1_rmse": rmse(top1, ys),
            "top1_median_ae": median_absolute_error(top1, ys),
            "top1_r2": r2(top1, ys),
        }
        for k in (1, 2, 3):
            entry[f"exact_top{k}"] = sum(hard_topk_exact(r["pred"], r["y_true"], k)
                                         for r in rows) / len(rows)
            entry[f"tol5_top{k}"] = sum(hard_topk_tol(r["pred"], r["y_true"], 5.0, k)
                                        for r in rows) / len(rows)
        for s in TEMP_SIGMAS:
            entry[f"micro_soft_s{s}"] = micro_soft(rows, s, 1)
            entry[f"paper_macro_soft_s{s}"] = paper_macro_soft(rows, s, 1)
            entry[f"soft_top3_s{s}"] = micro_soft(rows, s, 3)
        out[name] = entry
    # one worked paper-level uncertainty example on the main ensemble
    ens = rows_all.get("openplastic_coverage_ensemble")
    if ens:
        stat = lambda rs: paper_macro_soft(rs, 5.0, 1)
        bs = paper_clustered_bootstrap(ens, stat, n_boot=min(n_boot, 1000), seed=0)
        out["_bootstrap_example"] = {
            "system": "openplastic_coverage_ensemble", "metric": "paper_macro_soft_s5.0",
            **bs,
        }
    return out


# --------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out-dir", default="src/research/ph_benchmark/metric_study")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_ph_config()
    group_of = group_of_fn(cfg)
    meta, curves, pairs, preds = load_ph_rows()

    # label-set facts
    labels = [float(p["y_true"]) for p in preds["ph_baseline_prior"]]
    label_counts = Counter(labels)
    on_half = sum(c for v, c in label_counts.items() if abs(v * 2 - round(v * 2)) < 1e-9)
    # simulated constant baselines on the identical rows
    top_labels = [v for v, _ in label_counts.most_common(3)]
    systems: dict[str, list[dict]] = {}
    template = make_rows(preds["ph_baseline_prior"], meta, group_of)
    systems["constant_modal"] = constant_rows(template, top_labels, group_of)
    systems["constant_neutral"] = constant_rows(template, [7.0, 8.0, 6.0], group_of)
    for name in ("ph_baseline_prior", "ph_reg_kernel", "ph_pairs_ensemble"):
        systems[name] = make_rows(preds[name], meta, group_of)

    # ---------------------------------------------------------- per-repeat battery
    per_repeat: dict[str, list[dict]] = {name: [] for name in systems}
    for rep in (0, 1, 2):
        for name, rows in systems.items():
            sel = [r for r in rows if r["repeat"] == rep]
            per_repeat[name].append(metric_battery(sel, pairs, curves, group_of))

    aggregate: dict[str, dict[str, Any]] = {}
    for name, bats in per_repeat.items():
        agg = {}
        keys = [k for k in bats[0] if k not in ("pairwise", "retention", "error_buckets")]
        for k in keys:
            vals = [b[k] for b in bats]
            if all(v is not None for v in vals):
                agg[k] = {"mean": statistics.mean(vals),
                          "sd": statistics.stdev(vals) if len(vals) > 1 else 0.0,
                          "per_repeat": vals}
        pw = [b["pairwise"]["pairwise_accuracy_exp_balanced"] for b in bats]
        agg["pairwise"] = {
            "mean": statistics.mean(pw) if all(v is not None for v in pw) else None,
            "sd": statistics.stdev(pw) if len(pw) > 1 and all(v is not None for v in pw) else None,
            "per_repeat": pw,
            "resolved_pair_share": bats[0]["pairwise"]["resolved_pair_share"],
            "n_experiments": bats[0]["pairwise"]["n_experiments"],
        }
        for k in ("mean_retention", "median_retention", "mean_normalized_regret",
                  "zero_regret_share", "n_curves"):
            vals = [b["retention"].get(k) for b in bats]
            agg[f"retention_{k}"] = {
                "mean": statistics.mean(vals) if all(v is not None for v in vals) else None,
                "per_repeat": vals}
        agg["error_buckets"] = bats[0]["error_buckets"]
        aggregate[name] = agg

    # ------------------------------------------------------ candidate composites
    composites = {}
    for s in SIGMAS:
        composites[f"s{s}"] = {
            name: candidate_composite(
                aggregate[name][f"micro_soft_s{s}"]["mean"],
                aggregate[name][f"paper_macro_soft_s{s}"]["mean"],
                aggregate[name][f"soft_top3_s{s}"]["mean"],
                aggregate[name]["pairwise"]["mean"],
                aggregate[name]["pairwise"]["resolved_pair_share"])
            for name in systems}

    # composite uncertainty (paper-clustered, paired across systems)
    bootstrap = {f"s{s}": paired_composite_bootstrap(systems, pairs, s,
                                                     args.n_boot, args.seed)
                 for s in (0.25, 0.5, 0.75)}

    # ------------------------------------------------------------ ranking stability
    metric_dirs = {  # higher-is-better unless it is an error metric
        "top1_mae": False, "top1_rmse": False, "top1_median_ae": False, "top1_r2": True,
        **{f"exact_top{k}": True for k in (1, 2, 3)},
        **{f"tol0.5_top{k}": True for k in (1, 2, 3)},
        **{f"tol{t}_top1": True for t in TOLS},
        **{f"{f}_s{s}": True for s in SIGMAS
           for f in ("micro_soft", "paper_macro_soft", "group_macro_soft", "soft_top3")},
        "pairwise": True, "retention_mean_retention": True,
        **{f"candidate_s{s}": True for s in SIGMAS},
    }
    values_for_ranking: dict[str, dict[str, float]] = {}
    for name, agg in aggregate.items():
        for k in metric_dirs:
            if k in agg and agg[k]["mean"] is not None:
                values_for_ranking.setdefault(k, {})[name] = agg[k]["mean"]
    for s in SIGMAS:
        values_for_ranking[f"candidate_s{s}"] = {
            name: composites[f"s{s}"][name]["score"] for name in systems}
    rankings = {k: rank_systems(v, metric_dirs[k]) for k, v in values_for_ranking.items()}
    tau = {}
    rkeys = [k for k in rankings if k not in ("top1_r2",)]
    for i, a in enumerate(rkeys):
        for b in rkeys[i + 1:]:
            tau[f"{a} | {b}"] = kendall_between_rankings(rankings[a], rankings[b])

    # system-level correlation with MAE (n systems is small - indicative only)
    corr_mae = {k: spearman([values_for_ranking[k][s] for s in systems],
                            [values_for_ranking["top1_mae"][s] for s in systems])
                for k in rkeys if k != "top1_mae"}

    # per-repeat rank flips of the candidate composite (stored models only)
    flips = {}
    for s in SIGMAS:
        per_rep_ranks = []
        for rep in (0, 1, 2):
            comp = {}
            for name, rows in systems.items():
                b = metric_battery([r for r in rows if r["repeat"] == rep],
                                   pairs, curves, group_of)
                comp[name] = candidate_composite(
                    b[f"micro_soft_s{s}"], b[f"paper_macro_soft_s{s}"],
                    b[f"soft_top3_s{s}"],
                    b["pairwise"]["pairwise_accuracy_exp_balanced"],
                    b["pairwise"]["resolved_pair_share"])["score"]
            per_rep_ranks.append(rank_systems(comp, True))
        flips[f"s{s}"] = per_rep_ranks

    # ------------------------------------------------------- sensitivity analyses
    resolution = {name: resolution_perturbation(rows, pairs, curves, group_of, 0.5)
                  for name, rows in systems.items()}
    dominant = dominant_paper_analysis(systems, pairs, 0.5)
    groups = per_group_table(systems, 0.5)

    # an off-grid perfect recommender (true label +/- 0.25): analytical anchor
    anchor = {}
    for off in (0.0, 0.25, 0.5):
        anchor[f"err_{off}"] = {
            "exact_top1": 1.0 if off == 0 else 0.0,
            "tol0.5_top1": 1.0 if off <= 0.5 else 0.0,
            **{f"micro_soft_s{s}": math.exp(-0.5 * (off / s) ** 2) for s in SIGMAS},
        }

    study = {
        "meta": {
            "purpose": "protocol study ph_v0.2 -> candidate; no official numbers changed",
            "predictions_source": "results/ph/v0.1.0/models/*.json (stored out-of-fold, 3 repeats x 834)",
            "identical_predictions_across_metrics": True,
            "n_papers": dominant["n_papers"],
            "label_grid": {"integer": label_counts and on_half,
                           "on_0.5_grid_share": on_half / len(labels),
                           "distinct_labels": len(label_counts),
                           "most_common": [[v, c] for v, c in label_counts.most_common(6)]},
            "candidate_weights": CANDIDATE_WEIGHTS,
            "sigmas": list(SIGMAS),
            "n_boot": args.n_boot, "seed": args.seed,
        },
        "aggregate_metrics": aggregate,
        "candidate_composites": composites,
        "composite_bootstrap": bootstrap,
        "rankings": rankings,
        "kendall_tau_between_metric_rankings": tau,
        "spearman_vs_top1_mae": corr_mae,
        "per_repeat_rank_flips": flips,
        "resolution_perturbation": resolution,
        "off_grid_anchor": anchor,
        "dominant_papers": dominant,
        "per_group_soft_top1_s0.5": groups,
        "temperature_annex": temperature_annex(args.n_boot),
    }
    (out_dir / "ph_metric_study.json").write_text(json.dumps(study, indent=1))

    from ph_study_tables import write_tables                    # noqa: E402
    write_tables(study, out_dir / "ph_metric_study_tables.md")
    print(f"wrote {out_dir / 'ph_metric_study.json'}")
    print(f"wrote {out_dir / 'ph_metric_study_tables.md'}")


if __name__ == "__main__":
    main()
