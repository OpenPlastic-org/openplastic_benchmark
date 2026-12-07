"""Validate a pH submission against synthetic fixtures, without touching real labels.

pH analogue of scripts/validate_submission.py: checks structure, metadata, the required
interface, and the shape of what `predict` returns — against the ph_v0.5 continuous
contract (one finite real number in the physical pH scale) and the pH dataset's feature
schema. The temperature validator would fail a correct pH model (its fixtures use the
temperature grid), so pH submissions must be validated with this tool.

    python scripts/validate_ph_submission.py --model src/models/ph_baseline_prior
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmark.ph_task import (load_ph_config, model_input_view,  # noqa: E402
                               to_prediction_sample, load_ph_dataset,
                               validate_ph_continuous_prediction)
from benchmark.dataset import Record  # noqa: E402
from benchmark.validation import (ValidationError, load_model_module,  # noqa: E402
                                  validate_metadata, validate_structure)

POLYMERS = ["PET", "PCL", "PHB", "PLA", "SYNTHETIC_POLYMER_X"]
# Fake labels for the fixtures. Under ph_v0.5 labels are continuous values; these are
# invented, never published, and shaped like the real ones (mostly 5-10, some exact
# halves like the reported optima).
LABELS = [4.5, 5.0, 5.5, 6.0, 7.0, 7.5, 8.0, 9.0, 9.5, 10.0]


def synthetic_records(n: int, schema: dict[str, Any], kind: str,
                      labels: list[float], seed: int = 0) -> list[dict[str, Any]]:
    """Fake records shaped like the real pH ones. Values are invented, never published."""
    rng = random.Random(seed)
    feats = schema.get("input_features", {})
    out = []
    for i in range(n):
        f: dict[str, Any] = {}
        for name, spec in feats.items():
            if rng.random() < 0.25:
                f[name] = None                     # exercise the missing-value path
            elif spec["type"] == "categorical":
                allowed = spec.get("allowed_values") or ["a"]
                f[name] = rng.choice(allowed)
            else:
                f[name] = round(rng.uniform(0, 90), 3)
        rec: dict[str, Any] = {
            "id": f"synthetic_ph_{kind}_{i:05d}",
            "paper_id": f"paper_synthetic_{i % 7:03d}",
            "doi": None, "paper_year": 2020,
            "experiment_id": f"synthetic_ph_exp_{i:05d}",
            "enzyme_id": f"synthetic_enz_{i % 11:04d}",
            "enzyme_sequence": "".join(rng.choice("ACDEFGHIKLMNPQRSTVWY")
                                       for _ in range(rng.randint(120, 400))),
            "organism": "Synthetica ficta",
            "polymer": rng.choice(POLYMERS),
            "polymer_full_name": None,
            "features": f,
        }
        if kind == "optimal":
            rec["best_ph"] = float(rng.choice(labels))
            rec["tested_ph_values"] = None
            rec["label_source"] = "synthetic"
            if rng.random() < 0.5:                 # PAZY-style rows carry these
                rec["optimum_type"] = rng.choice(["interior", "boundary_low", "boundary_high"])
                rec["near_tie"] = False
        else:
            p1, p2 = rng.sample(labels, 2)
            rec.update(ph_1=float(p1), ph_2=float(p2),
                       preferred=rng.choice([1, 2]), comparison_weight=1.0)
        out.append(rec)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=60)
    args = ap.parse_args()

    path = Path(args.model).resolve()
    config = load_ph_config()
    task = config["task"]
    print(f"validating {path.name} (optimal-pH task)")

    try:
        for note in validate_structure(path):
            print(f"  note: {note}")
        meta = validate_metadata(path)
        if meta.get("task") not in (None, "optimal_ph"):
            raise ValidationError(
                f"metadata.json declares task {meta['task']!r}; this validator is for "
                f"the optimal-pH task")
        print(f"  metadata ok: {meta['name']} v{meta['version']}")
        if meta["external_data"]:
            print(f"  declares external data: {meta['external_data']}")
        if meta["pretrained_models"]:
            print(f"  declares pretrained models: {meta['pretrained_models']}")

        module = load_model_module(path)
        print("  model.py defines train() and predict()")

        try:
            schema = load_ph_dataset(config["dataset_version"], ROOT).schema
        except FileNotFoundError:
            schema = {"input_features": {}}
        opt = synthetic_records(args.n, schema, "optimal", LABELS, seed=0)
        prs = synthetic_records(args.n * 2, schema, "pair", LABELS, seed=1)

        model = module.train([model_input_view(r, training=True) for r in opt],
                             [model_input_view(r, training=True) for r in prs])
        print(f"  train() returned {type(model).__name__}")

        for rec in opt[:20]:
            s = to_prediction_sample(Record(rec))
            pred = module.predict(model, s)
            validate_ph_continuous_prediction(
                pred, task["prediction"]["ph_min"], task["prediction"]["ph_max"],
                where=rec["id"])
        print(f"  predict() returned one continuous pH value for 20 samples")

    except ValidationError as exc:
        print(f"\nINVALID: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"\nINVALID: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    print("  PASSED — structural validation only; no real labels were used")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
