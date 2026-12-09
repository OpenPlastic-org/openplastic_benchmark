"""Evaluate canonical optimal-pH models on the unified v0.0.1 benchmark.

The unified master dataset stores the optimal-pH labels, the within-setting pH
comparisons and the shared paper-level split that every task uses. This runner applies
the frozen ``ph_v0.5`` protocol (``configs/ph_config.yaml``: measured-activity
retention, paper-balanced) to any model that implements the standard submission
interface, without rebuilding data, features or the dataset version.

Examples
--------
    .venv/bin/python scripts/evaluate_unified_ph.py --model ph_baseline_prior
    .venv/bin/python scripts/evaluate_unified_ph.py --model active
    .venv/bin/python scripts/evaluate_unified_ph.py --model ph_reg_kernel \
        --limit-folds 1 --out runs/_smoke/ph_reg_kernel.json

A full run writes ``results/ph/v0.0.13/models/<canonical_id>.json`` (the input used by
``scripts/make_ph_leaderboard.py``). A ``--limit-folds`` run is marked partial and writes
under ``results/ph/v0.0.13/smoke/`` so it can never enter a published leaderboard.
Existing result files are never overwritten without an explicit ``--overwrite``.

Scoring is unchanged from ``benchmark.ph_evaluate``: each prediction is snapped to the
nearest MEASURED pH of its own experiment's activity-vs-pH curve and scored by the
fraction of the measured peak activity it retains, averaged paper-balanced. MAE, RMSE
and R2 are reported as pH-error diagnostics and never enter the score.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import resource
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmark import metrics as M  # noqa: E402
from benchmark.dataset import Dataset, Record, read_jsonl  # noqa: E402
from benchmark.evaluate import git_commit  # noqa: E402
from benchmark.ph_task import (  # noqa: E402
    PH_OUTCOME_FIELDS,
    build_ph_curves,
    compute_ph_activity_metrics,
    compute_ph_regression_metrics,
    load_ph_config,
    ph_activity_score,
    ph_input_schema_identity,
    to_prediction_sample,
    training_view,
    validate_ph_continuous_prediction,
)
from benchmark.splits import check_no_leakage, iter_folds, partition  # noqa: E402
from benchmark.validation import (  # noqa: E402
    ValidationError,
    load_model_module,
    validate_metadata,
    validate_sample_is_clean,
    validate_structure,
)
from scripts import model_catalog as CATALOG  # noqa: E402
from scripts.run import MASTER, MASTER_VERSION, SPLIT_FILE  # noqa: E402

TASK = "optimal_ph"
RESULTS_VERSION = "v0.0.13"
DATASET_VERSION = MASTER_VERSION
SPLIT_NAME = "cross_paper"

OPTIMAL_PATH = MASTER / "views/ph/optimal_ph.jsonl"
PAIRS_PATH = MASTER / "views/ph/ph_pairs.jsonl"
SCHEMA_PATH = MASTER / "views/ph/model_feature_schema.json"

# Identifiers and outcome-derived fields must never reach a model through `features`.
_PROTECTED_FEATURES = frozenset(PH_OUTCOME_FIELDS) | frozenset({
    "buffer", "id", "paper_id", "doi", "paper_year", "experiment_id",
})


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dataset_fingerprint() -> str:
    """Hash the two master pH views and the shared split file."""
    digest = hashlib.sha256()
    for path in (OPTIMAL_PATH, PAIRS_PATH, SPLIT_FILE):
        digest.update(path.name.encode())
        digest.update(_sha256_file(path).encode())
    return digest.hexdigest()


def load_optimal() -> list[dict[str, Any]]:
    return list(read_jsonl(OPTIMAL_PATH))


def load_pairs() -> list[dict[str, Any]]:
    return list(read_jsonl(PAIRS_PATH))


def load_splits() -> dict[str, Any]:
    return json.loads(SPLIT_FILE.read_text())


def fold_signature(rows: list[dict[str, Any]], splits: dict[str, Any]) -> str:
    """Stable hash of every held-out record id, per repeat/fold.

    Two models evaluated with the same split must produce the same signature. It is
    recorded in each result so a reader can verify that the test samples are identical.
    """
    digest = hashlib.sha256()
    for repeat, fold, test_papers in iter_folds(splits):
        test_ids = sorted(row["id"] for row in rows
                          if row["paper_id"] in test_papers)
        digest.update(f"{repeat}:{fold}\n".encode())
        digest.update("\n".join(test_ids).encode())
        digest.update(b"\n")
    return digest.hexdigest()


def coverage_audit(rows: list[dict[str, Any]], schema: dict[str, Any]) -> dict[str, Any]:
    """Polymer/sequence coverage and the input-leakage guards, recorded per run.

    The source view deliberately still contains ``buffer`` (stored datasets are
    immutable); the model-facing view is what must strip it. The audit therefore
    reports buffer separately and only fails on outcome/identifier keys appearing
    inside ``features``.
    """
    allowed = set(schema["input_features"])
    forbidden_in_features = sorted({
        key for row in rows for key in (row.get("features") or {})
        if key in _PROTECTED_FEATURES and key != "buffer"
    })
    return {
        "n_records": len(rows),
        "n_papers": len({row["paper_id"] for row in rows}),
        "polymer_present": sum(bool(row.get("polymer")) for row in rows),
        "polymer_missing": sum(not row.get("polymer") for row in rows),
        "sequence_present": sum(bool(row.get("enzyme_sequence")) for row in rows),
        "sequence_missing": sum(not row.get("enzyme_sequence") for row in rows),
        "enzyme_id_present": sum(bool(row.get("enzyme_id")) for row in rows),
        "esm_components_present": sum(
            any((row.get("features") or {}).get(f"esm_pc{i}") is not None
                for i in range(16)) for row in rows),
        "source_feature_keys_not_in_schema": sorted({
            key for row in rows for key in (row.get("features") or {})
            if key not in allowed
        }),
        "buffer_present_in_source": sum(
            "buffer" in (row.get("features") or {}) for row in rows),
        "protected_feature_keys_present": forbidden_in_features,
        "buffer_forbidden": "buffer" not in allowed,
        "outcome_fields": sorted(PH_OUTCOME_FIELDS),
    }


def validate_prediction_sample(sample: dict[str, Any], schema: dict[str, Any],
                               where: str = "") -> None:
    """Stricter than ``validate_sample_is_clean``: checks nested features too."""
    validate_sample_is_clean(sample, PH_OUTCOME_FIELDS)
    if "provenance" in sample:
        raise ValidationError(f"prediction input carries provenance ({where})")
    features = sample.get("features") or {}
    leaked = sorted(set(features) & _PROTECTED_FEATURES)
    if leaked:
        raise ValidationError(
            f"prediction features carry protected fields {leaked} ({where})")
    unknown = sorted(set(features) - set(schema["input_features"]))
    if unknown:
        raise ValidationError(
            f"prediction features contain keys outside the schema {unknown} ({where})")


def peak_memory_mb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports kilobytes, macOS bytes.
    return usage / (1024 * 1024) if sys.platform == "darwin" else usage / 1024


def resolve_model_dir(spec: str) -> Path:
    path = Path(spec)
    if path.is_dir():
        return path.resolve()
    canonical = CATALOG.resolve(spec)
    for candidate in (ROOT / "src" / "models" / canonical,
                      ROOT / "submissions" / canonical):
        if candidate.is_dir():
            return candidate.resolve()
    raise SystemExit(
        f"unknown model {spec!r}: pass a directory or a canonical id from "
        f"{Path('model_catalog.json').as_posix()}")


def evaluate_ph_model(model_dir: Path, limit_folds: int | None = None,
                      verbose: bool = True) -> dict[str, Any]:
    validate_structure(model_dir)
    meta = validate_metadata(model_dir)
    module = load_model_module(model_dir)

    config = load_ph_config()
    task_cfg, ev = config["task"], config["evaluation"]
    pred_cfg = task_cfg["prediction"]
    ph_min, ph_max = float(pred_cfg["ph_min"]), float(pred_cfg["ph_max"])
    groups = config["macro_groups"]
    score_scale = float(config["score"]["scale"])

    schema = json.loads(SCHEMA_PATH.read_text())
    optimal_raw = load_optimal()
    pairs_raw = load_pairs()
    splits = load_splits()
    optimal = [Record(row) for row in optimal_raw]
    pairs = [Record(row) for row in pairs_raw]
    data = Dataset(version=DATASET_VERSION, optimal=optimal, pairs=pairs,
                   schema=schema, metadata={})
    # Curves are evaluator-side provenance: they are never handed to a model.
    curves = build_ph_curves(data)
    audit = coverage_audit(optimal_raw, schema)
    if audit["protected_feature_keys_present"]:
        raise ValidationError(
            "master pH features carry protected fields: "
            f"{audit['protected_feature_keys_present']}")
    if not audit["buffer_forbidden"]:
        raise ValidationError("the pH model schema must forbid buffer inputs")

    per_repeat_rows: dict[int, list[dict[str, Any]]] = {}
    predictions: list[dict[str, Any]] = []
    fold_metrics: list[dict[str, Any]] = []
    train_times: list[float] = []
    predict_times: list[float] = []
    n_done = 0
    expected = int(splits["n_repeats"]) * int(splits["n_folds"])

    for repeat, fold, test_papers in iter_folds(splits):
        if limit_folds is not None and n_done >= limit_folds:
            break
        n_done += 1

        train_opt, test_opt = partition(optimal, test_papers)
        train_pair, _ = partition(pairs, test_papers)
        if not test_opt:
            continue
        # Enforced every fold, not assumed: this is the benchmark's core guarantee.
        check_no_leakage(train_opt, train_pair, test_opt)

        train_opt_view = training_view(train_opt)
        train_pair_view = training_view(train_pair)

        started = time.perf_counter()
        model = module.train(train_opt_view, train_pair_view)
        train_times.append(time.perf_counter() - started)

        started = time.perf_counter()
        fold_rows: list[dict[str, Any]] = []
        for rec in test_opt:
            sample = to_prediction_sample(rec)
            validate_prediction_sample(
                sample, schema, where=f"repeat {repeat} fold {fold} {rec.id}")
            ph = validate_ph_continuous_prediction(
                module.predict(model, sample), ph_min, ph_max,
                where=f"repeat {repeat} fold {fold} {rec.id}")
            fold_rows.append({
                "id": rec.id, "paper_id": rec.paper_id, "repeat": repeat,
                "fold": fold, "polymer": rec.get("polymer"),
                "label_source": rec.get("label_source"),
                "optimum_type": rec.get("optimum_type"),
                "y_true": float(rec["best_ph"]), "pred": ph,
            })
        predict_times.append(time.perf_counter() - started)

        per_repeat_rows.setdefault(repeat, []).extend(fold_rows)
        predictions.extend(fold_rows)

        fold_y = np.array([r["y_true"] for r in fold_rows], dtype=float)
        fold_p = np.array([r["pred"] for r in fold_rows], dtype=float)
        fold_act = compute_ph_activity_metrics(fold_rows, curves)
        fold_metrics.append({
            "repeat": repeat, "fold": fold,
            "n_train": len(train_opt), "n_test": len(test_opt),
            "n_train_pairs": len(train_pair),
            "train_seconds": round(train_times[-1], 4),
            "predict_seconds": round(predict_times[-1], 4),
            "openplastic_score": ph_activity_score(fold_act, score_scale),
            "macro_retention": fold_act["macro_retention"],
            "mae": M.mae(fold_y, fold_p),
            "rmse": M.rmse(fold_y, fold_p),
        })
        if verbose:
            print(f"  repeat {repeat} fold {fold}: {len(train_opt):>4} train / "
                  f"{len(test_opt):>3} test optimal, {len(train_pair):>6} train pairs",
                  flush=True)

    if not per_repeat_rows:
        raise ValidationError("no predictions were produced")

    # Pool within a repeat, then average across repeats. Each pooled repeat carries
    # every label exactly once (the folds partition all papers).
    per_repeat_metrics: list[dict[str, Any]] = []
    for repeat in sorted(per_repeat_rows):
        rows = per_repeat_rows[repeat]
        y = np.array([r["y_true"] for r in rows], dtype=float)
        p = np.array([r["pred"] for r in rows], dtype=float)
        m = compute_ph_regression_metrics(y, p, config,
                                          paper_ids=[r["paper_id"] for r in rows])
        m.update(compute_ph_activity_metrics(rows, curves))
        m["repeat"] = repeat
        m["openplastic_score"] = ph_activity_score(m, score_scale)
        per_repeat_metrics.append(m)

    scalar_keys = [k for k, v in per_repeat_metrics[0].items()
                   if isinstance(v, (int, float))
                   and k not in ("repeat", "n_samples", "openplastic_score")]
    summary: dict[str, Any] = {}
    for k in scalar_keys:
        mean, sd = M.mean_and_spread(per_repeat_metrics, k)
        summary[k] = round(mean, 6)
        summary[f"{k}_sd"] = round(sd, 6)

    all_rows = [r for rows in per_repeat_rows.values() for r in rows]
    y_all = np.array([r["y_true"] for r in all_rows], dtype=float)
    p_all = np.array([r["pred"] for r in all_rows], dtype=float)
    # The reported score is the score of the averaged metrics (the protocol's
    # aggregation rule); openplastic_score_sd is the spread of the per-repeat scores.
    summary["openplastic_score"] = ph_activity_score(summary, score_scale)
    _, score_sd = M.mean_and_spread(per_repeat_metrics, "openplastic_score")
    summary["openplastic_score_sd"] = round(score_sd, 6)
    summary["n_samples_per_repeat"] = int(per_repeat_metrics[0]["n_samples"])
    summary["train_seconds"] = round(float(np.mean(train_times)), 3)
    summary["predict_seconds"] = round(float(np.mean(predict_times)), 3)
    summary["peak_memory_mb"] = round(peak_memory_mb(), 1)

    otype = [r.get("optimum_type") for r in all_rows]
    interior = [i for i, t in enumerate(otype) if t == "interior"]
    interior_metrics = None
    if interior:                                # approved reporting rule: diagnostic
        m_int = compute_ph_regression_metrics(y_all[interior], p_all[interior], config)
        interior_metrics = {k: round(float(v), 6) for k, v in m_int.items()
                            if isinstance(v, (int, float))}

    canonical = CATALOG.resolve(model_dir.name)
    catalog_entry = CATALOG.entry(canonical, task=TASK) or {}
    status = "completed" if n_done >= expected else "partial"

    result = {
        "submission": {
            "directory": canonical,
            "name": (meta.get("display_name")
                     or catalog_entry.get("display_name") or meta["name"]),
            "version": meta.get("version"),
            "author": meta.get("author"),
            "affiliation": meta.get("affiliation"),
            "description": (catalog_entry.get("description")
                            or meta.get("description")),
            "architecture": (catalog_entry.get("architecture")
                             or meta.get("architecture")),
            "inputs": (catalog_entry.get("inputs") or meta.get("inputs")),
            "prediction": (catalog_entry.get("prediction")
                           or meta.get("prediction")),
            "limitations": (catalog_entry.get("limitations")
                            or meta.get("limitations")),
            "github_url": meta.get("github_url"),
            "publication_url": meta.get("publication_url"),
            "license": meta.get("license"),
            "external_data": meta.get("external_data", []),
            "pretrained_models": meta.get("pretrained_models", []),
        },
        "evaluation": {
            "task": TASK,
            "results_version": RESULTS_VERSION,
            "input_schema": ph_input_schema_identity(),
            "dataset_version": DATASET_VERSION,
            "protocol_version": config["protocol_version"],
            "split": SPLIT_NAME,
            "n_repeats": splits["n_repeats"],
            "n_folds": splits["n_folds"],
            "evaluations_run": n_done,
            "expected_evaluations": expected,
            "prediction": dict(pred_cfg),
            "score": {"kind": config["score"]["kind"], "scale": score_scale},
            "activity": dict(config["activity"]),
            "evaluated_utc": datetime.now(timezone.utc).strftime(
                "%Y-%m-%dT%H:%M:%SZ"),
            "evaluator_commit": git_commit(ROOT),
            "dataset_sha256": dataset_fingerprint(),
            "test_ids_sha256": fold_signature(optimal_raw, splits),
            "status": status,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "coverage": audit,
            "leakage_checks": {
                "paper_disjoint": True,
                "outcome_fields_stripped": True,
                "provenance_stripped_from_predictions": True,
                "buffer_absent_from_inputs": True,
                "measured_curves_evaluator_side_only": True,
            },
        },
        "metrics": summary,
        "per_repeat": per_repeat_metrics,
        "interior_only": {"n": len(interior), "metrics": interior_metrics},
        "breakdown": {
            "by_polymer": M.breakdown_regression(
                y_all, p_all, [r["polymer"] for r in all_rows], min_n=10),
            "by_label_source": M.breakdown_regression(
                y_all, p_all, [r["label_source"] for r in all_rows], min_n=10),
            "by_optimum_type": M.breakdown_regression(
                y_all, p_all, ["none" if t is None else t for t in otype], min_n=10),
            "by_ph_group": M.breakdown_regression(
                y_all, p_all, [M.group_of(v, groups) for v in y_all], min_n=1),
        },
        "predictions": all_rows,
        "fold_metrics": fold_metrics,
    }
    return result


def run_one(spec: str, limit_folds: int | None, out: Path | None,
            verbose: bool, overwrite: bool = False) -> dict[str, Any]:
    model_dir = resolve_model_dir(spec)
    model_id = CATALOG.resolve(model_dir.name)
    if out is None:
        candidate = (ROOT / "results" / "ph" / RESULTS_VERSION
                     / ("smoke" if limit_folds else "models") / f"{model_id}.json")
    else:
        candidate = out
    if candidate.exists() and not overwrite:
        raise SystemExit(
            f"refusing to overwrite existing result {candidate}; "
            "pass --overwrite to replace it")
    result = evaluate_ph_model(model_dir, limit_folds=limit_folds, verbose=verbose)
    partial = result["evaluation"]["status"] != "completed"

    if out is None:
        out = (ROOT / "results" / "ph" / RESULTS_VERSION / "smoke" / f"{model_id}.json"
               if partial else
               ROOT / "results" / "ph" / RESULTS_VERSION / "models" / f"{model_id}.json")
    if out.exists() and not overwrite:
        raise SystemExit(
            f"refusing to overwrite existing result {out}; pass --overwrite to replace it")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))

    metrics = result["metrics"]
    print(f"\n{result['submission']['name']}  ({DATASET_VERSION}, {SPLIT_NAME}, "
          f"{result['evaluation']['evaluations_run']}/"
          f"{result['evaluation']['expected_evaluations']} evaluations)")
    print(f"  OpenPlastic Score   {metrics['openplastic_score']:.2f} "
          f"± {metrics.get('openplastic_score_sd', float('nan')):.2f}")
    print(f"  MAE / RMSE / R2     {metrics['mae']:.3f} / {metrics['rmse']:.3f} / "
          f"{metrics['r2']:.3f} pH")
    print(f"  macro / micro ret.  {metrics['macro_retention']:.3f} / "
          f"{metrics['micro_retention']:.3f}")
    print(f"  scored / unscored   {int(metrics['n_scored'])} / "
          f"{int(metrics['n_unscored'])} records")
    print(f"  train / predict     {metrics['train_seconds']:.1f}s / "
          f"{metrics['predict_seconds']:.1f}s")
    print(f"  test-id signature   {result['evaluation']['test_ids_sha256'][:16]}...")
    print(f"  -> {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}")
    if partial:
        print("  partial run: not publishable")
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True,
                    help="canonical id, alias, model directory, or 'active'")
    ap.add_argument("--limit-folds", type=int, default=None,
                    help="run only the first N evaluations (smoke test; never published)")
    ap.add_argument("--out", type=Path, default=None,
                    help="result JSON path "
                         "(default: results/ph/v0.0.13/models/<id>.json)")
    ap.add_argument("--overwrite", action="store_true",
                    help="replace an existing result file (refused by default)")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    specs = (CATALOG.active_ids(TASK, RESULTS_VERSION)
             if args.model == "active" else [args.model])
    if len(specs) > 1 and args.out is not None:
        ap.error("--out names one result file; use --model for a single model")
    for spec in specs:
        run_one(spec, args.limit_folds, args.out, verbose=not args.quiet,
                overwrite=args.overwrite)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
