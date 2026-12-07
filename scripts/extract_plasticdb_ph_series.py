"""Extract condition-matched pH series from PlasticDB observations (B_plasticdb_series).

The pH analog of the temperature benchmark's B_sweep/pairs pipeline
(openplastic/prediction/build_dataset.py). PlasticDB's `experiments.properties` carries
only explicit optima (the A_reported rows), but `observations.csv` records actual
degradation readouts against experiments whose assay pH is known - so pH series can be
reconstructed wherever one setting was repeated across pH values. The structural rules
are the temperature pipeline's own, with pH as the SWEPT variable:

READOUT - `measurement_type` restricted to the temperature pipeline's 13-type
higher-is-better allowlist (monomer_released, weight_loss, activity_detected, ...);
value numeric and non-negative; assay pH numeric in (0, 14]. Readouts whose direction
is not established (molecular_weight_change, turbidity_change, mass_remaining, ...) are
never compared - they go to the auxiliary activity export only.

COMPARABLE GROUP - paper | measurement_type | unit | effective time (time_point in
hours, else the experiment duration). Readouts are only ever compared inside one group,
because nothing converts between a clear-zone diameter and a monomer concentration.

SETTING - group x interaction x assay temperature x substrate_form x method_category
(the temperature pipeline's SWEEP_KEY with pH swept). Only pH varies inside a setting;
unrelated experiments are never merged.

LABELS per setting (replicate-averaged means; deviations from the temperature pipeline
noted inline):
  - comparisons for >= 2 distinct pH values: every pair of distinct means, higher
    preferred, comparison_weight = 1/n_pairs (one setting, one vote total);
  - an optimum for >= 3 distinct pH values with a UNIQUE maximum; boundary maxima
    included and flagged `optimum_type`; near-ties (runner-up within 1 % relative)
    flagged; exact ties yield no optimum. Optima are deduplicated on
    (interaction_id, best_ph), mirroring the temperature build_labels rule.

Deviations from the temperature pipeline, all deliberate:
  - the per-(setting, pH) cell value is the replicate-averaged MEAN, not the per-cell
    max the temperature pipeline uses: the max of n replicates increases with n, which
    biases pairwise order toward the pH value that happens to have more replicates;
  - boundary maxima are included (temperature B kept interior peaks only), matching the
    pH task's own C_pazy_series standard;
  - experiments without a usable temperature stay in the pool (grouped under
    temperature = null) instead of being dropped: temperature is a fixed condition
    here, not the predicted variable.

--activity-out additionally exports every numeric activity-at-pH observation (any
measurement type, single-pH experiments included) as AUXILIARY records; types outside
the allowlist carry direction_class "direction_unestablished". These are never
optimal-pH labels and never enter the splits.

    python scripts/extract_plasticdb_ph_series.py \
        --out dataset/pazy_openplastic_candidate/plasticdb_ph_series.json \
        --activity-out dataset/pazy_openplastic_candidate/plasticdb_ph_activity.jsonl
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import types
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
SRC = (HERE / "../openplastic").resolve()
sys.path.insert(0, str(SRC / "prediction"))

# stub lightgbm exactly like scripts/build_ph_dataset.py; the Tm imputer is replaced and
# never constructs a model (no label of this tool depends on imputed Tm).
if "lightgbm" not in sys.modules:
    _lgb = types.ModuleType("lightgbm")
    _lgb.LGBMRegressor = object
    _lgb.LGBMClassifier = object
    sys.modules["lightgbm"] = _lgb
import build_dataset as bd  # noqa: E402


def _impute_tm_basic(df: pd.DataFrame, mode: str) -> pd.DataFrame:
    df = df.copy()
    df["tm_filled"] = df["tm_self"].fillna(df["tm_parent"])
    df["tm_known"] = df["tm_filled"].notna().astype(float)
    return df


bd.impute_tm = _impute_tm_basic

PH_MIN, PH_MAX = 0.0, 14.0
NEAR_TIE_REL = 0.99  # runner-up within 1 % relative of the maximum (C_pazy_series rule)


def load_comparable() -> pd.DataFrame:
    """Observations x experiment features, restricted to comparable degradation readouts."""
    E = pd.read_csv(SRC / "data/dataset/experiments.csv", low_memory=False)
    IF = bd.build_interaction_features(E, "aac")
    EF = bd.build_experiment_features(E, IF)
    O = pd.read_csv(SRC / "data/dataset/observations.csv", low_memory=False)
    n_obs = len(O)
    O = O[O["measurement_type"].isin(bd.HIGHER_IS_BETTER) & O["value"].notna()].copy()
    n_allow = len(O)
    O["value"] = pd.to_numeric(O["value"], errors="coerce")
    n_nonnum = int(O["value"].isna().sum())
    O = O[O["value"].notna()]
    n_neg = int((O["value"] < 0).sum())
    O = O[O["value"] >= 0]
    # same selection as the temperature pipeline: paper/interaction identity comes from
    # the experiment features, not from the observation row
    O = O[["id", "experiment_id", "measurement_type", "unit", "value",
           "time_point", "time_point_unit"]]
    df = O.merge(EF.drop(columns=["properties"]), on="experiment_id", how="inner")
    n_no_ef = len(O) - len(df)
    ph = pd.to_numeric(df["ph"], errors="coerce")
    n_ph_bad = int((ph.isna() | (ph <= PH_MIN) | (ph > PH_MAX)).sum())
    df = df[ph.notna() & (ph > PH_MIN) & (ph <= PH_MAX)].copy()
    df["ph"] = ph[ph.notna() & (ph > PH_MIN) & (ph <= PH_MAX)]
    tp_h = (pd.to_numeric(df["time_point"], errors="coerce")
            * df["time_point_unit"].map(bd.TIME_TO_H))
    df["time_h"] = tp_h.fillna(df["duration_h"])
    df["group"] = (df["paper_id"].astype(str) + "|" + df["measurement_type"] + "|" +
                   df["unit"].fillna("") + "|" + df["time_h"].round(3).astype(str))
    # temperature pipeline's SWEEP_KEY, with assay pH swept; T = null groups together
    df["setting"] = (
        df["group"] + "|" + df["interaction_id"].astype("Int64").astype(str) + "|" +
        df["T"].round(3).astype(str) + "|" + df["substrate_form"].astype(str) + "|" +
        df["method_category"].astype(str))
    audit = {
        "n_observations": n_obs,
        "n_observations_allowlisted": n_allow,
        "n_dropped_non_numeric": n_nonnum,
        "n_dropped_negative": n_neg,
        "n_dropped_no_experiment_features": n_no_ef,
        "n_dropped_ph_missing_or_out_of_range": n_ph_bad,
        "n_observations_used": len(df),
    }
    return df, audit


def cell_stats(g: pd.DataFrame) -> dict:
    return {
        "mean": float(g["value"].mean()),
        "n_replicates": int(len(g)),
        "experiment_ids": sorted(int(e) for e in g["experiment_id"].astype(int).unique()),
    }


def series_of_setting(g: pd.DataFrame) -> tuple[dict[int, dict] | None, dict]:
    """Replicate-averaged mean per pH inside one setting (+ representative metadata)."""
    cells = {float(ph): cell_stats(gg) for ph, gg in g.groupby("ph")}
    rep = g.sort_values("ph").iloc[0]
    meta = {
        "paper_id": int(rep["paper_id"]),
        "interaction_id": int(rep["interaction_id"]),
        "measurement_type": rep["measurement_type"],
        "unit": None if pd.isna(rep["unit"]) else str(rep["unit"]),
        "time_h": None if pd.isna(rep["time_h"]) else round(float(rep["time_h"]), 3),
        "assay_temperature_c": None if pd.isna(rep["T"]) else round(float(rep["T"]), 3),
        "substrate_form": None if pd.isna(rep["substrate_form"]) else str(rep["substrate_form"]),
        "method_category": (None if pd.isna(rep["method_category"])
                            else str(rep["method_category"])),
        "polymer": rep["plastic"] if isinstance(rep["plastic"], str) else None,
        "n_observations": int(len(g)),
        "representative_experiment_id": int(cells[sorted(cells)[0]]["experiment_ids"][0]),
    }
    if len(cells) < 2 or len({c["mean"] for c in cells.values()}) < 2:
        return None, meta
    return cells, meta


def extract() -> tuple[list[dict], list[dict], list[dict], dict]:
    df, audit = load_comparable()

    # auxiliary activity export: every numeric allowlisted-or-not observation at a known
    # pH, one row per (experiment, readout, time, pH) with replicate averaging
    activity = []
    A = pd.read_csv(SRC / "data/dataset/observations.csv", low_memory=False)
    E_ph = pd.read_csv(SRC / "data/dataset/experiments.csv", low_memory=False,
                       usecols=["id", "interaction_id", "paper_id", "ph",
                                "duration", "duration_unit"])
    A = A.merge(E_ph, left_on="experiment_id", right_on="id", how="inner",
                suffixes=("", "_exp"))
    A["value"] = pd.to_numeric(A["value"], errors="coerce")
    A = A[A["value"].notna() & (A["value"] >= 0)]
    A["ph_num"] = pd.to_numeric(A["ph"], errors="coerce")
    A = A[A["ph_num"].notna() & (A["ph_num"] > PH_MIN) & (A["ph_num"] <= PH_MAX)]
    tp_h = (pd.to_numeric(A["time_point"], errors="coerce")
            * A["time_point_unit"].map(bd.TIME_TO_H))
    dur_h = (pd.to_numeric(A["duration"], errors="coerce")
             * A["duration_unit"].map(bd.TIME_TO_H))
    A["time_h"] = tp_h.fillna(dur_h)
    for (eid, mt, unit, th, ph), g in A.groupby(
            ["experiment_id", "measurement_type", "unit", "time_h", "ph_num"],
            dropna=False, sort=True):
        iid = g["interaction_id"].iloc[0]
        activity.append({
            "experiment_id": int(eid),
            "interaction_id": (None if pd.isna(iid) else int(iid)),
            "paper_id": f"paper_{int(g['paper_id'].iloc[0]):04d}",
            "ph": round(float(ph), 6),
            "readout": {"measurement_type": mt, "unit": None if pd.isna(unit) else str(unit),
                        "time_h": None if th is None or pd.isna(th) else round(float(th), 3)},
            "mean_value": round(float(g["value"].mean()), 6),
            "n_replicates": int(len(g)),
            "direction_class": ("higher_is_better" if mt in bd.HIGHER_IS_BETTER
                                else "direction_unestablished"),
        })

    optima, comparisons = [], []
    mt_counter, poly_counter = Counter(), Counter()
    n_settings = n_series = 0
    for setting, g in df.groupby("setting", sort=True):
        n_settings += 1
        cells, meta = series_of_setting(g)
        if cells is None:
            continue
        n_series += 1
        phs = sorted(cells)
        means = {p: cells[p]["mean"] for p in phs}
        mt_counter[meta["measurement_type"]] += 1
        poly_counter[meta["polymer"]] += 1
        sid = setting
        prov = {
            "extraction": "scripts/extract_plasticdb_ph_series.py (temperature pipeline "
                          "setting rules, pH swept)",
            "setting_id": sid,
            **meta,
            "experiment_ph_values": phs,
            "experiment_mean_values": [round(means[p], 6) for p in phs],
            "experiment_replicates": [cells[p]["n_replicates"] for p in phs],
        }
        pairs = [(a, b) for a, b in itertools.combinations(phs, 2) if means[a] != means[b]]
        w = round(1.0 / len(pairs), 6)
        for a, b in pairs:
            hi, lo = (a, b) if means[a] > means[b] else (b, a)
            comparisons.append({
                "setting_id": sid, "paper_id": f"paper_{meta['paper_id']:04d}",
                "interaction_id": f"interaction_{meta['interaction_id']:06d}",
                "ph_1": hi, "ph_2": lo, "preferred": 1,
                "comparison_weight": w, "provenance": prov,
            })
        if len(phs) >= 3:
            vmax = max(means.values())
            argmax = [p for p in phs if means[p] == vmax]
            if len(argmax) > 1:
                continue
            p_star = argmax[0]
            runner = max((v for p, v in means.items() if p != p_star), default=None)
            optima.append({
                "setting_id": sid, "paper_id": f"paper_{meta['paper_id']:04d}",
                "interaction_id": f"interaction_{meta['interaction_id']:06d}",
                "best_ph": p_star,
                "optimum_type": ("boundary_low" if p_star == phs[0]
                                 else "boundary_high" if p_star == phs[-1] else "interior"),
                "near_tie": runner is not None and runner / vmax > NEAR_TIE_REL,
                "provenance": prov,
            })

    # one label per (interaction, value): repeated readouts of one interaction must not
    # inflate counts (temperature build_labels rule)
    seen, deduped = set(), []
    for o in sorted(optima, key=lambda r: (r["setting_id"], r["best_ph"])):
        key = (o["interaction_id"], o["best_ph"])
        if key in seen:
            continue
        seen.add(key)
        deduped.append(o)
    n_before_dedup = len(optima)

    audit.update({
        "n_settings": n_settings,
        "n_settings_with_series": n_series,
        "n_optima_before_interaction_dedup": n_before_dedup,
        "n_optima": len(deduped),
        "n_comparisons": len(comparisons),
        "settings_by_measurement_type": dict(mt_counter.most_common()),
        "settings_by_polymer": {str(k): v for k, v in poly_counter.most_common(15)},
        "n_activity_records": len(activity),
        "n_activity_direction_unestablished": sum(
            1 for r in activity if r["direction_class"] == "direction_unestablished"),
        "n_activity_papers": len({r["paper_id"] for r in activity}),
    })
    return deduped, comparisons, activity, audit


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out",
                    default=str(HERE / "data/dataset/pazy_openplastic_candidate/plasticdb_ph_series.json"))
    ap.add_argument("--activity-out",
                    default=str(HERE / "data/dataset/pazy_openplastic_candidate/plasticdb_ph_activity.jsonl"))
    args = ap.parse_args()

    optima, comparisons, activity, audit = extract()
    out = {
        "description": (
            "PlasticDB condition-matched pH series: the temperature benchmark's "
            "comparable-observation pipeline (13-type higher-is-better readout "
            "allowlist; group = paper|readout|unit|time; setting = group x interaction "
            "x temperature x substrate_form x method_category) with assay pH as the "
            "swept variable. Per-(setting, pH) cells average replicates (deliberate "
            "deviation from the temperature pipeline's per-cell max, which is "
            "replicate-count biased); boundary optima included and flagged; optima "
            "deduplicated on (interaction_id, best_ph)."),
        "audit": audit,
        "series_optima": optima, "series_comparisons": comparisons,
    }
    Path(args.out).write_text(json.dumps(out, indent=1))
    Path(args.activity_out).write_text(
        "".join(json.dumps(r) + "\n" for r in activity))
    print(json.dumps(audit, indent=1, default=str))
    print(f"wrote {args.out} and {args.activity_out}")


if __name__ == "__main__":
    main()
