"""Fixed, reproducible paper-level cross-validation splits.

The two datasets are split JOINTLY on paper_id. 153 of the 387 papers in v1.0 contribute
to both the optimal-temperature and the pairwise file, so splitting them independently
would place a paper's pairwise comparisons in training while its reported optimum sits in
the test fold — the comparisons that produced that optimum, leaking the answer.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def assign_folds(papers: list[str], n_folds: int, seed: int) -> dict[str, int]:
    """Deterministic paper -> fold. Sorted first so the result never depends on input order."""
    ordered = sorted(papers)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(ordered))
    return {ordered[int(p)]: i % n_folds for i, p in enumerate(perm)}


def build_splits(papers: set[str], n_repeats: int = 3, n_folds: int = 5,
                 base_seed: int = 0) -> dict[str, Any]:
    out = {
        "split_name": "cross_paper",
        "group_by": "paper_id",
        "n_repeats": n_repeats,
        "n_folds": n_folds,
        "base_seed": base_seed,
        "n_papers": len(papers),
        "note": ("Folds are assigned over the UNION of papers in both datasets, then "
                 "applied to both, so no paper appears in training for one dataset and "
                 "test for the other."),
        "repeats": [],
    }
    for rep in range(n_repeats):
        mapping = assign_folds(sorted(papers), n_folds, base_seed + rep)
        folds = []
        for f in range(n_folds):
            test = sorted(p for p, k in mapping.items() if k == f)
            folds.append({"fold": f, "test_papers": test,
                          "n_test_papers": len(test),
                          "n_train_papers": len(papers) - len(test)})
        out["repeats"].append({"repeat": rep, "seed": base_seed + rep, "folds": folds})
    return out


def load_splits(version: str = "v1.0.1", name: str = "cross_paper",
                root: Path | None = None) -> dict[str, Any]:
    path = (root or ROOT) / "data" / "splits" / version / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(f"no split file at {path}; run scripts/make_splits.py")
    return json.loads(path.read_text())


def iter_folds(splits: dict[str, Any]):
    """Yield (repeat, fold, test_papers) for all repeats x folds."""
    for rep in splits["repeats"]:
        for fold in rep["folds"]:
            yield rep["repeat"], fold["fold"], set(fold["test_papers"])


def partition(records, test_papers: set[str]):
    """Split any record list into (train, test) by paper membership."""
    train, test = [], []
    for r in records:
        (test if r.paper_id in test_papers else train).append(r)
    return train, test


def check_no_leakage(train_opt, train_pair, test_opt) -> None:
    """Raise if any training record shares a paper with the test fold."""
    test_papers = {r.paper_id for r in test_opt}
    for name, rows in (("optimal", train_opt), ("pairwise", train_pair)):
        bad = {r.paper_id for r in rows} & test_papers
        if bad:
            raise AssertionError(
                f"leakage: {len(bad)} test paper(s) present in {name} training data "
                f"(e.g. {sorted(bad)[:3]})")
