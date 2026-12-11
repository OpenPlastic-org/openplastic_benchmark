"""Feature-contribution and prediction-error analysis for the three-model roster.

Reads the published ``v0.0.14`` result files and fits one illustrative model per task on
the first shared fold to recover its feature attribution.  Nothing here changes a score,
a split or a stored result: the script writes a separate audit under
``analysis/v0.0.14/``.

    .venv/bin/python scripts/analyze_three_model_benchmark.py

Feature attribution is model-native:

* Ridge: absolute standardised coefficients, grouped by input family;
* LightGBM: gain importance, grouped the same way;
* Enzyme Prior: no feature matrix, so the audit reports identity coverage and the
  share of test records that fell back to the global prior.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any, Iterable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT))

from benchmark import metrics as M  # noqa: E402
from benchmark.dataset import Record, to_prediction_sample, training_view  # noqa: E402
from benchmark.ph_task import (  # noqa: E402
    to_prediction_sample as ph_prediction_sample,
    training_view as ph_training_view,
)
from benchmark.biodegradation import (  # noqa: E402
    training_view as degradation_training_view,
)
from benchmark.validation import load_model_module  # noqa: E402
from scripts import evaluate_unified as UNIFIED_TEMP  # noqa: E402
from scripts import evaluate_unified_ph as UNIFIED_PH  # noqa: E402
from scripts import evaluate_unified_degradation as UNIFIED_DEG  # noqa: E402
from scripts import model_catalog as CATALOG  # noqa: E402
from scripts.run import iter_folds, load_splits, read_jsonl  # noqa: E402

VERSION = "v0.0.14"
OUT = ROOT / "analysis" / VERSION
TASKS = ("temperature", "optimal_ph", "degradation")
MODEL_IDS = {
    "temperature": ("enzyme_prior", "ridge_regression", "openplastic_reg_kernel"),
    "optimal_ph": ("enzyme_prior", "ridge_regression", "ph_reg_kernel"),
    "degradation": ("enzyme_prior", "ridge_regression", "biodegradation_reg_kernel"),
}
MODEL_NAMES = {
    "temperature": {"enzyme_prior": "Enzyme Prior",
                    "ridge_regression": "Ridge Regression",
                    "openplastic_reg_kernel": "LightGBM"},
    "optimal_ph": {"enzyme_prior": "Enzyme Prior",
                   "ridge_regression": "Ridge Regression",
                   "ph_reg_kernel": "LightGBM"},
    "degradation": {"enzyme_prior": "Enzyme Prior",
                    "ridge_regression": "Ridge Regression",
                    "biodegradation_reg_kernel": "LightGBM"},
}


def _write_json(name: str, value: Any) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(value, indent=2) + "\n")


def _write_md(name: str, text: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(text)


def _enzyme_key(row: dict[str, Any]) -> str | None:
    enzyme_id = row.get("enzyme_id")
    if enzyme_id not in (None, ""):
        return f"id:{enzyme_id}"
    sequence = row.get("enzyme_sequence")
    if isinstance(sequence, str) and sequence.strip():
        return "seq:" + hashlib.sha256(sequence.strip().encode()).hexdigest()[:20]
    return None


def _seen_by_fold(rows: list[dict[str, Any]],
                  splits: dict[str, Any]) -> dict[tuple[int, int, str], bool]:
    """Whether each test record's enzyme identity appeared in that fold's training rows."""
    rows_by_id = {row["id"]: row for row in rows}
    out: dict[tuple[int, int, str], bool] = {}
    for repeat, fold, test_papers in iter_folds(splits):
        train_keys = {_enzyme_key(row) for row in rows
                      if row["paper_id"] not in test_papers}
        for row in rows:
            if row["paper_id"] not in test_papers:
                continue
            key = _enzyme_key(rows_by_id[row["id"]])
            out[(repeat, fold, row["id"])] = bool(key and key in train_keys)
    return out


def _group(name: str) -> str:
    text = name.lower()
    if text.startswith("missing:"):
        return "missingness indicator"
    if (text.startswith("seq:aa") or text.startswith("seq:dp")
            or text == "seq:log_length" or text.startswith("seq:composition")):
        return "sequence composition"
    if text.startswith("emb:") or "esm_" in text or text.startswith("f:esm"):
        return "ESM-2 sequence embedding"
    if "polymer_class" in text:
        return "polymer class"
    if "polymer" in text or text.endswith(":plastic") or text == "plastic":
        return "polymer identity"
    if "tm_" in text or "melting" in text:
        return "melting-temperature context"
    if any(key in text for key in ("log_time", "assay_temperature", "buffer",
                                   "duration", "temperature_c", "ph")):
        return "assay conditions"
    if any(key in text for key in ("domain", "family", "genus", "phylum",
                                   "actor", "thermo", "organism")):
        return "organism and taxonomy"
    if text.startswith("cat:"):
        return "categorical context"
    return "other schema features"


def _summarise_features(pairs: Iterable[tuple[str, float]],
                        top_n: int = 15) -> dict[str, Any]:
    pairs = [(name, float(value)) for name, value in pairs if value > 0]
    total = sum(value for _, value in pairs)
    if not total:
        return {"total_importance": 0.0, "groups": {}, "top_features": []}
    groups: defaultdict[str, float] = defaultdict(float)
    for name, value in pairs:
        groups[_group(name)] += value
    ordered = sorted(pairs, key=lambda item: (-item[1], item[0]))
    return {
        "total_importance": total,
        "groups": {name: value / total for name, value in
                   sorted(groups.items(), key=lambda item: -item[1])},
        "top_features": [
            {"feature": name, "importance": value / total}
            for name, value in ordered[:top_n]
        ],
    }


def _ridge_importance(bundle: dict[str, Any]) -> list[tuple[str, float]]:
    numeric = list(bundle["numeric_keys"])
    names = numeric + [f"missing:{name}" for name in numeric]
    if bundle["categorical_keys"]:
        names += list(bundle["encoder"].get_feature_names_out(
            bundle["categorical_keys"]))
    coefficients = np.asarray(bundle["regressor"].coef_, dtype=float)
    if len(names) != len(coefficients):
        # Defensive: never silently pair the wrong names with coefficients.
        names = [f"feature_{i}" for i in range(len(coefficients))]
    return [(name, abs(float(value))) for name, value in zip(names, coefficients)]


def _lightgbm_importance(model: Any, names: list[str]) -> list[tuple[str, float]]:
    values = np.asarray(model.booster_.feature_importance(importance_type="gain"),
                        dtype=float)
    if len(names) != len(values):
        names = [f"feature_{i}" for i in range(len(values))]
    return [(name, float(value)) for name, value in zip(names, values)]


def _degradation_feature_names(numeric: int, encoder: Any) -> list[str]:
    names = (["seq:log_length"]
             + [f"seq:aa_{amino}" for amino in "ACDEFGHIKLMNPQRSTVWY"]
             + [f"seq:dp_{index:02d}" for index in range(64)]
             + [f"emb:{index:02d}" for index in range(16)])
    if encoder is not None:
        names += [f"cat:{name}" for name in
                  encoder.get_feature_names_out(["polymer", "polymer_class"])]
    return names


def _first_fold(task: str):
    splits = load_splits()
    repeat, fold, test_papers = next(iter_folds(splits))
    if task == "temperature":
        rows = UNIFIED_TEMP.load_rows("temperature")
        opt = [Record(row) for row in rows]
        train_opt = [row for row in opt if row.paper_id not in test_papers]
        pairs = [Record(row) for row in UNIFIED_TEMP.load_pair_rows()]
        train_pairs = [row for row in pairs if row.paper_id not in test_papers]
        return (training_view(train_opt), training_view(train_pairs),
                rows, test_papers, repeat, fold)
    if task == "optimal_ph":
        rows = UNIFIED_PH.load_optimal()
        opt = [Record(row) for row in rows]
        train_opt = [row for row in opt if row.paper_id not in test_papers]
        pairs = [Record(row) for row in UNIFIED_PH.load_pairs()]
        train_pairs = [row for row in pairs if row.paper_id not in test_papers]
        return (ph_training_view(train_opt), ph_training_view(train_pairs),
                rows, test_papers, repeat, fold)
    rows = list(read_jsonl(UNIFIED_DEG.VIEW_PATH))
    train = [row for row in rows if row["paper_id"] not in test_papers]
    return degradation_training_view(train), [], rows, test_papers, repeat, fold


def _resolve(model_id: str) -> Path:
    for candidate in (ROOT / "src" / "models" / model_id,
                      ROOT / "submissions" / model_id):
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(model_id)


def feature_contributions() -> dict[str, Any]:
    report: dict[str, Any] = {"generated_utc": datetime.now(timezone.utc)
                              .strftime("%Y-%m-%dT%H:%M:%SZ"),
                              "results_version": VERSION, "tasks": {}}
    for task in TASKS:
        train_opt, train_pairs, rows, test_papers, repeat, fold = _first_fold(task)
        task_report: dict[str, Any] = {
            "first_fold": {"repeat": repeat, "fold": fold,
                           "n_train": len(train_opt), "n_test": sum(
                               row["paper_id"] in test_papers for row in rows)},
            "models": {},
        }
        for model_id in MODEL_IDS[task]:
            module = load_model_module(_resolve(model_id))
            entry: dict[str, Any] = {"model": model_id,
                                     "display_name": MODEL_NAMES[task][model_id]}
            if model_id == "enzyme_prior":
                train_ids = Counter(_enzyme_key(row) for row in train_opt)
                test_ids = [_enzyme_key(row) for row in rows
                            if row["paper_id"] in test_papers]
                seen = [key for key in test_ids if key and key in train_ids]
                entry.update({
                    "kind": "identity_prior",
                    "identity": {
                        "train_identities": len(train_ids),
                        "test_records": len(test_ids),
                        "test_with_identity": sum(bool(key) for key in test_ids),
                        "seen_identity_records": len(seen),
                        "seen_identity_fraction": (len(seen) / len(test_ids)
                                                   if test_ids else None),
                        "fallback_records": len(test_ids) - len(seen),
                        "fallback_fraction": ((len(test_ids) - len(seen))
                                              / len(test_ids) if test_ids else None),
                    },
                })
                task_report["models"][model_id] = entry
                continue

            model = module.train(train_opt, train_pairs)
            if task == "degradation":
                if "bundles" in model:
                    entry["kind"] = "linear"
                    entry["endpoints"] = {}
                    for endpoint, bundle in model["bundles"].items():
                        if bundle and bundle.get("regressor") is not None:
                            entry["endpoints"][endpoint] = _summarise_features(
                                _ridge_importance(bundle))
                    if entry["endpoints"]:
                        combined: defaultdict[str, float] = defaultdict(float)
                        for summary in entry["endpoints"].values():
                            for group, value in summary["groups"].items():
                                combined[group] += value
                        entry["groups"] = {
                            name: value / len(entry["endpoints"])
                            for name, value in sorted(combined.items(),
                                                      key=lambda item: -item[1])
                        }
                else:
                    entry["kind"] = "lightgbm"
                    entry["endpoints"] = {}
                    encoder = model["encoder"]["polymer"]
                    names = _degradation_feature_names(101, encoder)
                    for endpoint, fitted in model["models"].items():
                        entry["endpoints"][endpoint] = _summarise_features(
                            _lightgbm_importance(fitted, names))
                    combined = defaultdict(float)
                    for summary in entry["endpoints"].values():
                        for group, value in summary["groups"].items():
                            combined[group] += value
                    entry["groups"] = {
                        name: value / len(entry["endpoints"])
                        for name, value in sorted(combined.items(),
                                                  key=lambda item: -item[1])
                    }
            elif "bundle" in model:
                entry["kind"] = "linear"
                bundle = model["bundle"]
                if bundle and bundle.get("regressor") is not None:
                    entry.update(_summarise_features(_ridge_importance(bundle)))
            elif "model" in model and "names" in model:
                entry["kind"] = "lightgbm"
                entry.update(_summarise_features(
                    _lightgbm_importance(model["model"], model["names"])))
            task_report["models"][model_id] = entry
        report["tasks"][task] = task_report
    return report


def _bucket_temperature(value: float) -> str:
    if value <= 30:
        return "low (<=30 C)"
    if value <= 50:
        return "moderate (30-50 C)"
    if value <= 70:
        return "high (50-70 C)"
    return "very high (>70 C)"


def _bucket_ph(value: float) -> str:
    if value < 5:
        return "acidic (<5)"
    if value <= 9:
        return "middle (5-9)"
    return "alkaline (>9)"


def _error_block(rows: list[dict[str, Any]], prediction_key: str) -> dict[str, Any]:
    errors = [abs(float(row["y_true"]) - float(row[prediction_key])) for row in rows]
    return {
        "n": len(rows),
        "mae": mean(errors) if errors else None,
        "bias": mean(float(row[prediction_key]) - float(row["y_true"])
                     for row in rows) if rows else None,
    }


def _group_errors(rows: list[dict[str, Any]], key, value_fn,
                  prediction_key: str) -> dict[str, Any]:
    buckets: defaultdict[str, list[float]] = defaultdict(list)
    for row in rows:
        buckets[str(key(row))].append(
            abs(float(row["y_true"]) - float(row[prediction_key])))
    return {name: {"n": len(values), "mae": mean(values)}
            for name, values in sorted(buckets.items())}


def _temperature_errors() -> dict[str, Any]:
    rows = UNIFIED_TEMP.load_rows("temperature")
    splits = load_splits()
    seen = _seen_by_fold(rows, splits)
    rows_by_id = {row["id"]: row for row in rows}
    report: dict[str, Any] = {}
    for model_id in MODEL_IDS["temperature"]:
        result = json.loads((ROOT / "results" / VERSION / "models"
                             / f"{model_id}.json").read_text())
        predictions = result["predictions"]
        for row in predictions:
            row["top1"] = float(row["pred"][0])
            row["top3_min"] = min(
                abs(float(row["y_true"]) - float(value)) for value in row["pred"])
            row["temperature_group"] = _bucket_temperature(float(row["y_true"]))
            row["seen"] = seen.get((row["repeat"], row["fold"], row["id"]), False)
        overall = {
            "n": len(predictions),
            "top1_mae": M.mae(np.asarray([row["y_true"] for row in predictions]),
                              np.asarray([row["top1"] for row in predictions])),
            "top3_min_mae": mean(row["top3_min"] for row in predictions),
            "top1_accuracy_5c": mean(row["top1"] == row["y_true"]
                                     or abs(row["top1"] - row["y_true"]) <= 5
                                     for row in predictions),
            "top3_accuracy_5c": mean(row["top3_min"] <= 5 for row in predictions),
            "notes": "top-1 is the first recommendation; top-3 accuracy uses the "
                     "closest of the three, matching the protocol tolerance.",
        }
        report[model_id] = {
            "overall": overall,
            "by_temperature_group": _group_errors(
                predictions, lambda row: row["temperature_group"], None, "top1"),
            "by_label_source": _group_errors(
                predictions, lambda row: row["label_source"], None, "top1"),
            "by_polymer_top10": dict(sorted(
                _group_errors(predictions, lambda row: row["polymer"], None, "top1")
                .items(), key=lambda item: -item[1]["n"])[:10]),
            "by_identity_seen": _group_errors(
                predictions, lambda row: "seen" if row["seen"] else "unseen",
                None, "top1"),
        }
    return report


def _ph_errors() -> dict[str, Any]:
    rows = UNIFIED_PH.load_optimal()
    splits = load_splits()
    seen = _seen_by_fold(rows, splits)
    report: dict[str, Any] = {}
    for model_id in MODEL_IDS["optimal_ph"]:
        result = json.loads((ROOT / "results" / "ph" / VERSION / "models"
                             / f"{model_id}.json").read_text())
        predictions = result["predictions"]
        for row in predictions:
            row["pred"] = float(row["pred"])
            row["ph_group"] = _bucket_ph(float(row["y_true"]))
            row["seen"] = seen.get((row["repeat"], row["fold"], row["id"]), False)
        report[model_id] = {
            "overall": {
                "n": len(predictions),
                "mae": M.mae(np.asarray([row["y_true"] for row in predictions]),
                             np.asarray([row["pred"] for row in predictions])),
                "rmse": M.rmse(np.asarray([row["y_true"] for row in predictions]),
                               np.asarray([row["pred"] for row in predictions])),
                "within_0_5_ph": mean(abs(row["pred"] - row["y_true"]) <= 0.5
                                      for row in predictions),
                "within_1_ph": mean(abs(row["pred"] - row["y_true"]) <= 1.0
                                    for row in predictions),
            },
            "by_ph_group": _group_errors(
                predictions, lambda row: row["ph_group"], None, "pred"),
            "by_label_source": _group_errors(
                predictions, lambda row: row["label_source"], None, "pred"),
            "by_optimum_type": _group_errors(
                predictions, lambda row: row["optimum_type"] or "unspecified",
                None, "pred"),
            "by_polymer_top10": dict(sorted(
                _group_errors(predictions, lambda row: row["polymer"], None, "pred")
                .items(), key=lambda item: -item[1]["n"])[:10]),
            "by_identity_seen": _group_errors(
                predictions, lambda row: "seen" if row["seen"] else "unseen",
                None, "pred"),
        }
    return report


def _degradation_errors() -> dict[str, Any]:
    rows = list(read_jsonl(UNIFIED_DEG.VIEW_PATH))
    splits = load_splits()
    seen = _seen_by_fold(rows, splits)
    report: dict[str, Any] = {}
    for model_id in MODEL_IDS["degradation"]:
        result = json.loads((ROOT / "results" / "biodegradation" / VERSION
                             / "models" / f"{model_id}.json").read_text())
        model_report: dict[str, Any] = {"endpoints": {}}
        for endpoint, item in result["endpoints"].items():
            predictions = item["predictions"]
            for row in predictions:
                row["pred"] = float(row["pred"])
                row["seen"] = seen.get((row["repeat"], row["fold"], row["id"]), False)
            model_report["endpoints"][endpoint] = {
                "overall": _error_block(predictions, "pred"),
                "by_source": _group_errors(
                    predictions, lambda row: row["source"], None, "pred"),
                "by_polymer_top10": dict(sorted(
                    _group_errors(predictions, lambda row: row["polymer"], None, "pred")
                    .items(), key=lambda item: -item[1]["n"])[:10]),
                "by_identity_seen": _group_errors(
                    predictions, lambda row: "seen" if row["seen"] else "unseen",
                    None, "pred"),
            }
        report[model_id] = model_report
    return report


def _pct(value: float | None) -> str:
    return "-" if value is None else f"{value*100:.1f}%"


def _num(value: float | None, digits: int = 2) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def _feature_markdown(report: dict[str, Any]) -> str:
    lines = ["# Feature contributions", "",
             "One illustrative model per task is fitted on the first shared fold "
             "(repeat 0, fold 0). Importances are model-native and normalised within "
             "each model: absolute standardised Ridge coefficients or LightGBM gain. "
             "They describe how the fitted model uses its inputs; they are not causal "
             "effects and they do not change any score.", ""]
    for task, label in (("temperature", "Temperature"),
                        ("optimal_ph", "Optimal pH"),
                        ("degradation", "Degradation")):
        lines += [f"## {label}", "",
                  "| Model | Input family | Share of attribution |", "|---|---|---:|"]
        for model_id in MODEL_IDS[task]:
            entry = report["tasks"][task]["models"][model_id]
            if entry.get("kind") == "identity_prior":
                identity = entry["identity"]
                lines.append(
                    f"| {entry['display_name']} | enzyme identity only | "
                    f"{_pct(identity['seen_identity_fraction'])} of test records "
                    f"matched a training identity; {_pct(identity['fallback_fraction'])} "
                    f"used the global prior |")
                continue
            groups = entry.get("groups") or {}
            for group, share in groups.items():
                lines.append(f"| {entry['display_name']} | {group} | {_pct(share)} |")
        lines.append("")
        for model_id in MODEL_IDS[task]:
            entry = report["tasks"][task]["models"][model_id]
            if entry.get("kind") == "identity_prior":
                continue
            top = entry.get("top_features") or []
            if top:
                lines.append(f"**{entry['display_name']} top features:** " +
                             ", ".join(f"`{item['feature']}` ({_pct(item['importance'])})"
                                       for item in top[:10]))
                lines.append("")
    return "\n".join(lines) + "\n"


def _error_markdown(errors: dict[str, Any]) -> str:
    lines = ["# Prediction errors", "",
             "Out-of-fold errors from the published `v0.0.14` result files. "
             "Temperature uses the official 5 C tolerance; pH error is diagnostic "
             "under the measured-activity score; degradation errors are in percentage "
             "points and each endpoint is kept separate.", ""]
    for task, label in (("temperature", "Temperature"),
                        ("optimal_ph", "Optimal pH"),
                        ("degradation", "Degradation")):
        lines += [f"## {label}", ""]
        if task == "temperature":
            lines += ["| Model | N | Top-1 MAE (C) | Top-3 min MAE (C) | Top-1 @5 C | Top-3 @5 C |",
                      "|---|---:|---:|---:|---:|---:|"]
            for model_id in MODEL_IDS[task]:
                overall = errors[task][model_id]["overall"]
                lines.append(
                    f"| {MODEL_NAMES[task][model_id]} | {overall['n']} | "
                    f"{_num(overall['top1_mae'])} | {_num(overall['top3_min_mae'])} | "
                    f"{_pct(overall['top1_accuracy_5c'])} | "
                    f"{_pct(overall['top3_accuracy_5c'])} |")
        elif task == "optimal_ph":
            lines += ["| Model | N | MAE (pH) | RMSE (pH) | within 0.5 | within 1.0 |",
                      "|---|---:|---:|---:|---:|---:|"]
            for model_id in MODEL_IDS[task]:
                overall = errors[task][model_id]["overall"]
                lines.append(
                    f"| {MODEL_NAMES[task][model_id]} | {overall['n']} | "
                    f"{_num(overall['mae'])} | {_num(overall['rmse'])} | "
                    f"{_pct(overall['within_0_5_ph'])} | "
                    f"{_pct(overall['within_1_ph'])} |")
        else:
            lines += ["| Model | Endpoint | N | MAE (pp) | Bias (pp) |",
                      "|---|---|---:|---:|---:|"]
            for model_id in MODEL_IDS[task]:
                for endpoint, entry in errors[task][model_id]["endpoints"].items():
                    overall = entry["overall"]
                    lines.append(
                        f"| {MODEL_NAMES[task][model_id]} | {endpoint} | "
                        f"{overall['n']} | {_num(overall['mae'])} | "
                        f"{_num(overall['bias'])} |")
        lines.append("")
        # Seen vs unseen identity is the cleanest shared breakdown.
        lines += ["**By enzyme identity coverage (Top-1 / scalar MAE):**", "",
                  "| Model | Seen in training | Unseen / fallback |", "|---|---:|---:|"]
        for model_id in MODEL_IDS[task]:
            if task == "degradation":
                blocks = [entry["by_identity_seen"] for entry in
                          errors[task][model_id]["endpoints"].values()]
                seen_n = sum(block.get("seen", {}).get("n", 0) for block in blocks)
                seen_mae = (sum(block.get("seen", {}).get("mae", 0)
                                * block.get("seen", {}).get("n", 0) for block in blocks)
                            / seen_n if seen_n else None)
                unseen_n = sum(block.get("unseen", {}).get("n", 0) for block in blocks)
                unseen_mae = (sum(block.get("unseen", {}).get("mae", 0)
                                  * block.get("unseen", {}).get("n", 0) for block in blocks)
                              / unseen_n if unseen_n else None)
            else:
                block = errors[task][model_id]["by_identity_seen"]
                seen_n = block.get("seen", {}).get("n", 0)
                seen_mae = block.get("seen", {}).get("mae")
                unseen_n = block.get("unseen", {}).get("n", 0)
                unseen_mae = block.get("unseen", {}).get("mae")
            lines.append(
                f"| {MODEL_NAMES[task][model_id]} | {_num(seen_mae)} (n={seen_n}) | "
                f"{_num(unseen_mae)} (n={unseen_n}) |")
        lines.append("")
        lines += ["Full per-group breakdowns are in `prediction_errors.json`.", ""]
    return "\n".join(lines) + "\n"


def main() -> int:
    contributions = feature_contributions()
    errors = {"generated_utc": datetime.now(timezone.utc)
              .strftime("%Y-%m-%dT%H:%M:%SZ"),
              "results_version": VERSION,
              "tasks": {
                  "temperature": _temperature_errors(),
                  "optimal_ph": _ph_errors(),
                  "degradation": _degradation_errors(),
              }}
    _write_json("feature_contributions.json", contributions)
    _write_json("prediction_errors.json", errors)
    _write_md("feature_contributions.md", _feature_markdown(contributions))
    _write_md("prediction_errors.md", _error_markdown(errors["tasks"]))
    readme = "\n".join([
        f"# Three-model benchmark analysis ({VERSION})", "",
        "Generated by `scripts/analyze_three_model_benchmark.py` from the published "
        "`v0.0.14` result files. The roster is Enzyme Prior, Ridge Regression and "
        "LightGBM; the split, labels and scoring protocols are unchanged from Data 2.0.",
        "",
        "- [`feature_contributions.md`](feature_contributions.md) — model-native "
        "feature attribution by input family.",
        "- [`prediction_errors.md`](prediction_errors.md) — out-of-fold error "
        "breakdowns, including seen vs unseen enzyme identity.",
        "- `feature_contributions.json`, `prediction_errors.json` — machine-readable "
        "versions of the same tables.",
        "",
        "Feature attribution comes from one illustrative fit on the first shared fold; "
        "it is descriptive, not causal. All scores remain those of the stored result "
        "files.",
    ]) + "\n"
    _write_md("README.md", readme)
    print(f"wrote analysis to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
