"""Auto-generated markdown tables for the pH protocol study (used by the report).

Pure formatting over scripts/ph_metric_study.py output; every number comes from the
study JSON so the report tables can't drift from the computed values.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SYSTEM_ORDER = ["ph_pairs_ensemble", "ph_baseline_prior", "ph_reg_kernel",
                "constant_modal", "constant_neutral"]
SYSTEM_LABEL = {
    "ph_pairs_ensemble": "pH-PairsEnsemble (stored)",
    "ph_baseline_prior": "pH-Baseline-Prior (stored, polymer-only)",
    "ph_reg_kernel": "pH-RegKernel (stored)",
    "constant_modal": "constant (modal triple)",
    "constant_neutral": "constant (7.0/8.0/6.0)",
}


def _fmt(x, nd=3):
    if x is None:
        return "—"
    return f"{x:.{nd}f}"


def _row(cells):
    return "| " + " | ".join(str(c) for c in cells) + " |"


def _table(header, rows):
    out = [_row(header), _row(["---"] * len(header))]
    out.extend(_row(r) for r in rows)
    return "\n".join(out)


def _agg(agg, key, nd=3):
    v = agg.get(key)
    if not v or v.get("mean") is None:
        return "—"
    return f"{v['mean']:.{nd}f} ± {v['sd']:.{nd}f}"


def headline(study) -> str:
    rows = []
    for s in SYSTEM_ORDER:
        agg = study["aggregate_metrics"][s]
        pw = agg["pairwise"]
        rows.append([
            SYSTEM_LABEL[s],
            _agg(agg, "top1_mae", 3), _agg(agg, "top1_rmse", 3),
            _agg(agg, "top1_median_ae", 3), _agg(agg, "top1_r2", 3),
            _agg(agg, "exact_top1"), _agg(agg, "exact_top3"),
            _agg(agg, "tol0.5_top1"), _agg(agg, "tol0.5_top3"),
            _fmt(pw["mean"]) + f" ({pw['resolved_pair_share']:.0%} res.)",
            _fmt(agg["retention_mean_retention"]["mean"]) + f" (n={agg['retention_n_curves']['mean']:.0f})",
        ])
    return _table(
        ["system", "MAE", "RMSE", "MedAE", "R²", "exact top-1", "exact top-3",
         "tol±0.5 top-1", "tol±0.5 top-3", "pairwise (res.)", "retention (n)"], rows)


def soft_grid(study) -> str:
    sigmas = study["meta"]["sigmas"]
    rows = []
    for s in SYSTEM_ORDER:
        agg = study["aggregate_metrics"][s]
        for fam in ("micro_soft", "paper_macro_soft", "group_macro_soft", "soft_top3"):
            rows.append([SYSTEM_LABEL[s], fam] +
                        [_fmt(agg[f"{fam}_s{sg}"]["mean"]) for sg in sigmas])
    return _table(["system", "metric"] + [f"σ={sg}" for sg in sigmas], rows)


def composites(study) -> str:
    rows = []
    for sg, comp in study["candidate_composites"].items():
        for s in SYSTEM_ORDER:
            c = comp[s]
            boot = study["composite_bootstrap"].get(sg)
            ci = (boot["per_system_ci"][s] if boot and s in boot["per_system_ci"] else None)
            rows.append([sg, SYSTEM_LABEL[s], _fmt(c["score"]),
                         f"[{ci['ci_low']:.2f}, {ci['ci_high']:.2f}]" if ci else "—",
                         _fmt(c["pairwise_coverage"], 2) if c["pairwise_coverage"] is not None else "—"])
    return _table(["σ", "system", "candidate score (0-100)", "95% paper-bootstrap CI",
                   "pairwise coverage"], rows)


def paired_deltas(study) -> str:
    rows = []
    for sg, boot in study["composite_bootstrap"].items():
        for pair, d in boot["paired_deltas"].items():
            rows.append([sg, pair, _fmt(d["delta_point"], 2),
                         f"[{d['ci_low']:.2f}, {d['ci_high']:.2f}]",
                         _fmt(d["p_delta_positive"], 3)])
    return _table(["σ", "contrast (A − B)", "Δ candidate score", "95% CI",
                   "P(Δ > 0)"], rows)


def rankings(study) -> str:
    rk = study["rankings"]
    rows = [[k, " > ".join(SYSTEM_LABEL[s].split(" (")[0] for s in v)]
            for k, v in sorted(rk.items())]
    return _table(["metric", "ranking (best → worst)"], rows)


def tau_vs_candidate(study, sigma=0.5) -> str:
    key = f"candidate_s{sigma}"
    rows = []
    for k, v in sorted(study["kendall_tau_between_metric_rankings"].items()):
        if f" | {key}" in k or k.startswith(key + " | "):
            other = k.replace(f" | {key}", "").replace(f"{key} | ", "")
            rows.append([other, _fmt(v, 2)])
    return _table([f"metric ranking vs candidate σ={sigma} ranking", "Kendall τ"], rows)


def resolution(study) -> str:
    rows = []
    for s in SYSTEM_ORDER:
        for label, b in study["resolution_perturbation"][s].items():
            rows.append([SYSTEM_LABEL[s], label,
                         _fmt(b["exact_top1"]), _fmt(b["tol0.25_top1"]),
                         _fmt(b["tol0.5_top1"]), _fmt(b["tol0.75_top1"]),
                         _fmt(b["micro_soft_s0.5"]), _fmt(b["top1_mae"])])
    return _table(["system", "perturbation", "exact top-1", "tol±0.25", "tol±0.5",
                   "tol±0.75", "micro soft σ=0.5", "MAE"], rows)


def anchor(study) -> str:
    rows = []
    for label, b in study["off_grid_anchor"].items():
        rows.append([label, _fmt(b["exact_top1"]), _fmt(b["tol0.5_top1"])] +
                    [_fmt(b[f"micro_soft_s{s}"]) for s in study["meta"]["sigmas"]])
    return _table(["model = truth + offset", "exact top-1", "tol±0.5"] +
                  [f"soft σ={s}" for s in study["meta"]["sigmas"]], rows)


def dominant(study) -> str:
    d = study["dominant_papers"]
    rows = [[p["paper_id"], p["n"], f"{p['share']:.1%}"] for p in d["top5_papers"]]
    rows.append(["— all remaining papers —",
                 d["n_rows"] - sum(p["n"] for p in d["top5_papers"]), ""])
    out = _table(["paper", "records (3 repeats pooled)", "share"], rows)
    loo = ["", "", "", "Leave-largest-paper-out Δ of candidate score (σ=0.5)"]
    rows2 = []
    for s in SYSTEM_ORDER:
        e = d["leave_largest_paper_out"][s]
        rows2.append([SYSTEM_LABEL[s], _fmt(e["full"], 2), _fmt(e["without_largest_paper"], 2),
                      f"{e['delta']:+.2f}"])
    return out + "\n\n" + _table(
        ["system", "candidate score (full)", "without largest paper", "Δ"], rows2)


def per_group(study) -> str:
    rows = []
    for g in study["per_group_soft_top1_s0.5"]:
        n = g.pop("n_rows")
        rows.append([g["group"], n] + [_fmt(g[s]) for s in SYSTEM_ORDER if s in g])
    return _table(["pH group (of true label)", "n"] +
                  [SYSTEM_LABEL[s].split(" (")[0] for s in SYSTEM_ORDER if True], rows)


def error_buckets(study) -> str:
    rows = []
    for s in SYSTEM_ORDER:
        for b in study["aggregate_metrics"][s]["error_buckets"]:
            rows.append([SYSTEM_LABEL[s].split(" (")[0], b["abs_err"], f"{b['share']:.1%}",
                         _fmt(b["soft_s0.25"]), _fmt(b["soft_s0.5"]),
                         _fmt(b["soft_s0.75"]), _fmt(b["tol0.5_hit"], 2)])
    return _table(["system", "|err| bucket of top-1", "share", "soft σ=0.25",
                   "soft σ=0.5", "soft σ=0.75", "tol±0.5 hit"], rows)


def temperature(study) -> str:
    ann = study["temperature_annex"]
    rows = []
    for name, e in ann.items():
        if name.startswith("_"):
            continue
        rows.append([name, _fmt(e["top1_mae"], 2), _fmt(e["top1_r2"], 3),
                     _fmt(e["exact_top1"]), _fmt(e["tol5_top1"]),
                     _fmt(e["micro_soft_s2.5"]), _fmt(e["micro_soft_s5.0"]),
                     _fmt(e["micro_soft_s7.5"]), _fmt(e["paper_macro_soft_s5.0"])])
    return _table(["temperature model (stored, unmodified)", "MAE °C", "R²",
                   "exact top-1", "tol±5 top-1", "soft σ=2.5", "soft σ=5",
                   "soft σ=7.5", "paper-macro soft σ=5"], rows)


def write_tables(study: dict, path: Path) -> None:
    parts = [
        "# pH metric study — auto-generated tables\n",
        f"_Source: `ph_metric_study.json` (n_boot={study['meta']['n_boot']}, "
        f"seed={study['meta']['seed']}). Generated tables only; narrative and "
        "interpretation live in `PHASE11_METRIC_STUDY.md`._\n",
        "## 1. Traditional + current-protocol metrics (mean ± sd over 3 repeats)\n",
        headline(study), "\n",
        "## 2. Soft accuracy family across σ\n",
        soft_grid(study), "\n",
        "## 3. Candidate composite (0.40 micro / 0.30 paper-macro / 0.20 soft-top3 / 0.10 pairwise)\n",
        composites(study), "\n",
        "## 4. Paired paper-clustered bootstrap contrasts\n",
        paired_deltas(study), "\n",
        "## 5. System ranking per metric\n",
        rankings(study), "\n",
        "## 6. Agreement with the candidate ranking\n",
        tau_vs_candidate(study), "\n",
        "## 7. Grid-resolution perturbation (all recommendations shifted)\n",
        resolution(study), "\n",
        "## 8. Analytical anchor: perfect model with a fixed offset from the label\n",
        anchor(study), "\n",
        "## 9. Dominant papers and leave-largest-paper-out stability\n",
        dominant(study), "\n",
        "## 10. Per-group soft top-1 (σ=0.5)\n",
        per_group(study), "\n",
        "## 11. Error-bucket profile of the top-1 recommendation\n",
        error_buckets(study), "\n",
        "## 12. Temperature annex (stored predictions, no retraining, no protocol change)\n",
        temperature(study), "\n",
    ]
    path.write_text("\n".join(parts))
