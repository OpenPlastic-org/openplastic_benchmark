"""Generate the fixed cross-validation splits for the pH task. Run once per version."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark.splits import build_splits  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

ap = argparse.ArgumentParser()
ap.add_argument("--version", default="v0.1.0")
ap.add_argument("--n-repeats", type=int, default=3)
ap.add_argument("--n-folds", type=int, default=5)
ap.add_argument("--force", action="store_true")
a = ap.parse_args()

opt = [json.loads(l) for l in open(ROOT / "dataset" / "ph" / a.version / "optimal_ph.jsonl")]
prs = [json.loads(l) for l in open(ROOT / "dataset" / "ph" / a.version / "ph_pairs.jsonl")]
papers = {r["paper_id"] for r in opt} | {r["paper_id"] for r in prs}

out = ROOT / "splits" / "ph" / a.version / "cross_paper.json"
if out.exists() and not a.force:
    raise SystemExit(f"{out} already exists. Splits are frozen once published; "
                     f"pass --force only when creating a new dataset version.")
splits = build_splits(papers, a.n_repeats, a.n_folds, base_seed=0)
splits["note"] = ("Folds are assigned over the UNION of papers in both pH datasets, then "
                  "applied to both, so no paper appears in training for one dataset and "
                  "test for the other. Independent of the temperature task's splits.")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(splits, indent=2))
print(f"{splits['n_papers']} papers -> {a.n_repeats} repeats x {a.n_folds} folds")
for rep in splits["repeats"]:
    sizes = [f["n_test_papers"] for f in rep["folds"]]
    print(f"  repeat {rep['repeat']} (seed {rep['seed']}): test papers per fold {sizes}")
print(f"wrote {out.relative_to(ROOT)}")
