"""Generate the fixed cross-validation splits. Run once per dataset version."""
import argparse, json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark.dataset import load_dataset
from benchmark.scoring import load_config
from benchmark.splits import build_splits

ROOT = Path(__file__).resolve().parents[1]

ap = argparse.ArgumentParser()
ap.add_argument("--version", default=None)
ap.add_argument("--force", action="store_true", help="overwrite an existing split file")
a = ap.parse_args()

cfg = load_config()
version = a.version or cfg["dataset_version"]
data = load_dataset(version, ROOT)
out = ROOT / "data" / "splits" / version / "cross_paper.json"
if out.exists() and not a.force:
    raise SystemExit(f"{out} already exists. Splits are frozen once published; "
                     f"pass --force only when creating a new dataset version.")
ev = cfg["evaluation"]
splits = build_splits(data.papers, ev["n_repeats"], ev["n_folds"], base_seed=0)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(splits, indent=2))
print(f"{splits['n_papers']} papers -> {ev['n_repeats']} repeats x {ev['n_folds']} folds")
for rep in splits["repeats"]:
    sizes = [f['n_test_papers'] for f in rep['folds']]
    print(f"  repeat {rep['repeat']} (seed {rep['seed']}): test papers per fold {sizes}")
print(f"wrote {out.relative_to(ROOT)}")
