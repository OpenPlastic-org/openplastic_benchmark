"""The official OpenPlastic Score, and deterministic leaderboard ordering."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: Path | None = None) -> dict[str, Any]:
    import yaml
    return yaml.safe_load((path or (ROOT / "benchmark" / "config.yaml")).read_text())


def openplastic_score(metrics: dict[str, Any], weights: dict[str, float],
                      scale: float = 100.0) -> float:
    """Weighted blend of the six accuracy metrics, on a 0-100 scale.

    Every input must be an accuracy in [0, 1]; a missing or NaN component makes the
    score undefined rather than silently counting as zero, so a model cannot climb the
    board by failing to produce one.
    """
    total = 0.0
    for key, w in weights.items():
        v = metrics.get(key)
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return float("nan")
        if not 0.0 <= float(v) <= 1.0:
            raise ValueError(f"{key} = {v} is not an accuracy in [0, 1]")
        total += w * float(v)
    return round(scale * total, 4)


def _sort_key(entry: dict[str, Any], keys: Sequence[str],
              descending: set[str]) -> tuple:
    out: list[Any] = []
    for k in keys:
        v = entry.get(k)
        if isinstance(v, str):
            out.append(v)                       # names always ascend
            continue
        if v is None or (isinstance(v, float) and math.isnan(v)):
            out.append(math.inf)                # missing sorts last either way
            continue
        out.append(-float(v) if k in descending else float(v))
    return tuple(out)


def rank_entries(entries: list[dict[str, Any]], metric: str,
                 config: dict[str, Any]) -> list[dict[str, Any]]:
    """Rank by one metric, with the configured tie-break chain applied after it.

    Ordering is fully determined by the entries themselves — no dependence on input
    order — so regenerating the leaderboard always produces the same file.
    """
    lb = config["leaderboard"]
    descending = set(lb["descending_metrics"])
    chain = [metric] + [k for k in lb["tie_break"] if k != metric]
    ordered = sorted(entries, key=lambda e: _sort_key(e, chain, descending))
    out = []
    for i, e in enumerate(ordered, start=1):
        row = dict(e)
        row["rank"] = i
        out.append(row)
    return out


def leaderboard_metrics(config: dict[str, Any]) -> list[str]:
    """Metrics that get their own ranking, in the order they appear on the site."""
    return [
        "openplastic_score",
        "micro_top1", "micro_top2", "micro_top3",
        "macro_top1", "macro_top2", "macro_top3",
        "top1_mae", "macro_top1_mae", "top1_rmse",
        "top2_min_mae", "top3_min_mae",
        "acc_within_10c_top1", "acc_within_10c_top3",
        "pairwise_accuracy",
        "train_seconds", "predict_seconds",
    ]
