"""Validate a submission against synthetic fixtures, without touching real labels.

Checks structure, metadata, the required interface, and the shape of what `predict`
returns. Fixtures are generated here and are obviously fake, so a submission can be
rejected for being malformed before it consumes an evaluation slot.

    python scripts/validate_submission.py --model src/models/my_model
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmark.dataset import OUTCOME_FIELDS, load_dataset  # noqa: E402
from benchmark.scoring import load_config                    # noqa: E402
from benchmark.validation import (ValidationError, load_model_module,  # noqa: E402
                                  validate_metadata, validate_prediction,
                                  validate_structure)

POLYMERS = ["PET", "PCL", "PHB", "SYNTHETIC_POLYMER_X"]


def synthetic_records(n: int, schema: dict[str, Any], kind: str,
                      seed: int = 0) -> list[dict[str, Any]]:
    """Fake records shaped like the real ones. Values are invented, never published."""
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
                f[name] = round(rng.uniform(0, 80), 3)
        rec: dict[str, Any] = {
            "id": f"synthetic_{kind}_{i:05d}",
            "paper_id": f"paper_synthetic_{i % 7:03d}",
            "doi": None, "paper_year": 2020,
            "experiment_id": f"synthetic_exp_{i:05d}",
            "enzyme_id": f"synthetic_enz_{i % 11:04d}",
            "enzyme_sequence": "".join(rng.choice("ACDEFGHIKLMNPQRSTVWY")
                                       for _ in range(rng.randint(120, 400))),
            "organism": "Synthetica ficta",
            "polymer": rng.choice(POLYMERS),
            "polymer_full_name": None,
            "features": f,
        }
        if kind == "optimal":
            rec["best_temperature"] = float(rng.choice([20, 30, 40, 50, 60, 70, 80, 90]))
            rec["tested_temperatures"] = None
            rec["label_source"] = "synthetic"
        else:
            t1, t2 = rng.sample([20, 30, 40, 50, 60, 70, 80, 90], 2)
            rec.update(temperature_1=float(t1), temperature_2=float(t2),
                       preferred=rng.choice([1, 2]), comparison_weight=1.0)
        out.append(rec)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=60)
    args = ap.parse_args()

    path = Path(args.model).resolve()
    config = load_config()
    task = config["task"]
    print(f"validating {path.name}")

    try:
        for note in validate_structure(path):
            print(f"  note: {note}")
        meta = validate_metadata(path)
        print(f"  metadata ok: {meta['name']} v{meta['version']}")
        if meta["external_data"]:
            print(f"  declares external data: {meta['external_data']}")
        if meta["pretrained_models"]:
            print(f"  declares pretrained models: {meta['pretrained_models']}")

        module = load_model_module(path)
        print("  model.py defines train() and predict()")

        try:
            schema = load_dataset(config["dataset_version"], ROOT).schema
        except FileNotFoundError:
            schema = {"input_features": {}}
        opt = synthetic_records(args.n, schema, "optimal", seed=0)
        prs = synthetic_records(args.n * 2, schema, "pair", seed=1)

        model = module.train(opt, prs)
        print(f"  train() returned {type(model).__name__}")

        grid = task["temperature_grid"]
        for rec in opt[:20]:
            sample = {k: v for k, v in rec.items() if k not in OUTCOME_FIELDS}
            for ident in ("id", "paper_id", "doi", "paper_year", "experiment_id"):
                sample.pop(ident, None)
            pred = module.predict(model, sample)
            validate_prediction(pred, grid, task["n_recommendations"],
                                task["temperature_min"], task["temperature_max"],
                                task["require_distinct"], where=rec["id"])
        print(f"  predict() returned {task['n_recommendations']} valid distinct "
              f"temperatures for 20 samples")

        if callable(getattr(module, "score_temperature", None)):
            s = module.score_temperature(model, sample, 50.0)
            float(s)
            print("  score_temperature() present; pairwise diagnostic will be reported")
        else:
            print("  score_temperature() not implemented (optional)")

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
