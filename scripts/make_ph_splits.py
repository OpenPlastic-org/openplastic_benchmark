"""Generate the fixed cross-validation splits for the pH task. Run once per version."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark.splits import build_splits  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

ap = argparse.ArgumentParser()
ap.add_argument("--version", default="v0.1.0")
ap.add_argument("--n-repeats", type=int, default=3)
ap.add_argument("--n-folds", type=int, default=5)
ap.add_argument("--force", action="store_true")
ap.add_argument("--anchor-from", default=None,
                help="preserve the exact fold assignment of every paper present in this "
                     "earlier split version (e.g. v0.1.0) so existing test papers stay "
                     "test papers; only NEW papers are assigned, deterministically and "
                     "balanced into the smallest folds")
a = ap.parse_args()

opt = [json.loads(l) for l in open(ROOT / "data" / "dataset" / "ph" / a.version / "optimal_ph.jsonl")]
prs = [json.loads(l) for l in open(ROOT / "data" / "dataset" / "ph" / a.version / "ph_pairs.jsonl")]
papers = {r["paper_id"] for r in opt} | {r["paper_id"] for r in prs}

out = ROOT / "data" / "splits" / "ph" / a.version / "cross_paper.json"
if out.exists() and not a.force:
    raise SystemExit(f"{out} already exists. Splits are frozen once published; "
                     f"pass --force only when creating a new dataset version's splits.")


def anchored_splits(anchor: dict) -> dict:
    """v<anchor>'s assignments kept verbatim; new papers balanced into smallest folds."""
    out = {
        "split_name": "cross_paper",
        "group_by": "paper_id",
        "n_repeats": a.n_repeats,
        "n_folds": a.n_folds,
        "base_seed": 0,
        "n_papers": len(papers),
        "anchored_from": a.anchor_from,
        "n_new_papers": len(papers - anchor_papers),
        "note": ("Fold assignment of every paper present in the anchor version is kept "
                 "verbatim (existing test sets are preserved); only new papers are "
                 "assigned - in sorted order, permuted with the repeat's seed, each "
                 "into the currently smallest fold (ties to the lowest fold index). "
                 "No paper appears in training for one dataset version and test for "
                 "another."),
        "repeats": [],
    }
    for rep_anchor in anchor["repeats"]:
        rep = rep_anchor["repeat"]
        mapping = {}
        for fold in rep_anchor["folds"]:
            for p in fold["test_papers"]:
                mapping[p] = fold["fold"]
        missing = (anchor_papers & papers) - set(mapping)
        if missing:
            raise SystemExit(f"repeat {rep}: anchor does not cover papers {sorted(missing)}")
        new = sorted(papers - anchor_papers)
        sizes = [sum(1 for v in mapping.values() if v == f) for f in range(a.n_folds)]
        rng = np.random.default_rng(anchor["base_seed"] + rep)
        for p in [new[int(i)] for i in rng.permutation(len(new))]:
            f = min(range(a.n_folds), key=lambda k: (sizes[k], k))
            mapping[p] = f
            sizes[f] += 1
        folds = []
        for f in range(a.n_folds):
            test = sorted(p for p, k in mapping.items() if k == f)
            folds.append({"fold": f, "test_papers": test,
                          "n_test_papers": len(test),
                          "n_train_papers": len(papers) - len(test)})
        out["repeats"].append({"repeat": rep, "seed": anchor["base_seed"] + rep,
                               "folds": folds})
    return out


anchor_papers: set[str] = set()
anchor = None
if a.anchor_from:
    anchor_path = ROOT / "data" / "splits" / "ph" / a.anchor_from / "cross_paper.json"
    anchor = json.loads(anchor_path.read_text())
    anchor_papers = {p for rep in anchor["repeats"]
                     for fold in rep["folds"] for p in fold["test_papers"]}
    missing_old = anchor_papers - papers
    if missing_old:
        raise SystemExit(f"papers in the anchor splits but not in dataset "
                         f"{a.version}: {sorted(missing_old)[:5]} ...")

if anchor is None:
    splits = build_splits(papers, a.n_repeats, a.n_folds)
else:
    splits = anchored_splits(anchor)

out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(splits, indent=1))
if anchor:
    old_assign = {rep["repeat"]: {p: fold["fold"] for fold in rep["folds"]
                                  for p in fold["test_papers"]}
                  for rep in anchor["repeats"]}
    new_assign = {rep["repeat"]: {p: fold["fold"] for fold in rep["folds"]
                                  for p in fold["test_papers"]}
                  for rep in splits["repeats"]}
    kept = sum(1 for rep, m in old_assign.items()
               for p, f in m.items() if new_assign[rep].get(p) == f)
    total = sum(len(m) for m in old_assign.values())
    print(f"anchored on {a.anchor_from}: {kept}/{total} anchor test assignments "
          f"preserved, {splits['n_new_papers']} new papers assigned")
sizes = [[f["n_test_papers"] for f in rep["folds"]] for rep in splits["repeats"]]
print(f"wrote {out} with {splits['n_papers']} papers, test sizes {sizes}")
