"""Lightweight identity + sequence + polymer baselines for the unified dataset.

These are deliberately small models: no embedding generation, no hyper-parameter
search, no assay-condition inputs. A record is described by

    enzyme identity  -> PlasticDB ``enzyme_id`` when present, otherwise the sha256 of
                        the confirmed ``enzyme_sequence`` (never invented)
    polymer          -> canonical ``polymer`` string

Predictions come from the most specific group that exists in the training fold:

    enzyme_polymer  same enzyme and same polymer
    enzyme          same enzyme, any polymer
    polymer         same polymer, any enzyme
    global          all training labels

The hierarchy is a fallback chain, not a tuned blend: there are no free weights.

Records without a sequence stay eligible through ``enzyme_id``, and records with
neither fall back to the polymer/global tiers. Nothing is imputed.

The temperature model picks three distinct grid points with a weighted greedy
coverage rule (the reference polymer-only baseline's rule, extended with tiers);
the pH and degradation models return tier-weighted means. Degradation keeps one
table per endpoint so mass loss, depolymerization and conversion are never mixed.

Artifacts are plain JSON (gzip for the trained tables), so a run is reproducible
and ``scripts/predict.py`` can load it without any training code.
"""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

TEMPERATURE_GRID = [20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0]
TEMPERATURE_TOLERANCE = 5.0
TIERS = ("enzyme_polymer", "enzyme", "polymer", "global")
DEFAULT_ORDER = [40.0, 50.0, 60.0]
DEGRADATION_ENDPOINTS = (
    "mass_loss_percent",
    "depolymerization_percent",
    "conversion_percent",
)
# Fields a model may see. Targets, paper ids, provenance and assay outcomes are not
# in this list, so they cannot leak into a fit or a prediction.
SAMPLE_FIELDS = ("enzyme_id", "enzyme_sequence", "polymer", "polymer_class")


def sample_view(row: dict[str, Any]) -> dict[str, Any]:
    """The only view of a record a model is allowed to consume."""
    return {key: row[key] for key in SAMPLE_FIELDS if row.get(key) is not None}


def enzyme_key(sample: dict[str, Any]) -> str | None:
    """Stable enzyme identity; sequence digest only when no id exists."""
    enzyme_id = sample.get("enzyme_id")
    if enzyme_id not in (None, ""):
        return f"id:{enzyme_id}"
    sequence = sample.get("enzyme_sequence")
    if isinstance(sequence, str) and sequence.strip():
        digest = hashlib.sha256(sequence.strip().encode()).hexdigest()[:20]
        return f"seq:{digest}"
    return None


def polymer_key(sample: dict[str, Any]) -> str | None:
    polymer = sample.get("polymer")
    if polymer in (None, ""):
        return None
    return str(polymer).strip().lower()


def tier_keys(sample: dict[str, Any]) -> dict[str, str]:
    enzyme, polymer = enzyme_key(sample), polymer_key(sample)
    keys: dict[str, str] = {}
    if enzyme and polymer:
        keys["enzyme_polymer"] = f"{enzyme}\x1f{polymer}"
    if enzyme:
        keys["enzyme"] = enzyme
    if polymer:
        keys["polymer"] = polymer
    keys["global"] = ""  # least specific, always last
    return keys


# ------------------------------------------------------------------ fitting helpers
def _bump_count(table: dict, key: str, label: float) -> None:
    cell = table.setdefault(key, {})
    text = f"{label:g}"
    cell[text] = cell.get(text, 0) + 1


def _bump_sum(table: dict, key: str, value: float) -> None:
    cell = table.setdefault(key, [0.0, 0])
    cell[0] += float(value)
    cell[1] += 1


def _empty_tables() -> dict[str, dict]:
    return {tier: {} for tier in TIERS}


def select_cell(tables: dict[str, dict], sample: dict[str, Any]):
    """Most specific non-empty group for this sample, or None."""
    for tier, key in tier_keys(sample).items():
        cell = tables[tier].get(key)
        if cell:
            return cell
    return None


def fit_temperature(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    tables = _empty_tables()
    used = 0
    for row in rows:
        label = row.get("best_temperature")
        if label is None:
            continue
        label = round(float(label), 1)
        used += 1
        for tier, key in tier_keys(sample_view(row)).items():
            _bump_count(tables[tier], key, label)
    return {
        "task": "temperature",
        "grid": list(TEMPERATURE_GRID),
        "tolerance": TEMPERATURE_TOLERANCE,
        "selection": "most_specific",
        "tables": tables,
        "n_train_records": used,
        "n_train_papers": len({row.get("paper_id") for row in rows}),
    }


def _fit_regression(rows: Iterable[dict[str, Any]], value_key: str) -> dict[str, dict]:
    tables = _empty_tables()
    for row in rows:
        value = row.get(value_key)
        if value is None:
            continue
        for tier, key in tier_keys(sample_view(row)).items():
            _bump_sum(tables[tier], key, float(value))
    return tables


def fit_ph(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    rows = list(rows)
    return {
        "task": "ph",
        "selection": "most_specific",
        "tables": _fit_regression(rows, "best_ph"),
        "n_train_records": sum(1 for r in rows if r.get("best_ph") is not None),
        "n_train_papers": len({r.get("paper_id") for r in rows}),
    }


def fit_degradation(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    rows = list(rows)
    tables = {}
    counts = {}
    for endpoint in DEGRADATION_ENDPOINTS:
        endpoint_rows = [r for r in rows if r.get("endpoint") == endpoint]
        tables[endpoint] = _fit_regression(endpoint_rows, "degradation_percent")
        counts[endpoint] = sum(
            1 for r in endpoint_rows if r.get("degradation_percent") is not None)
    return {
        "task": "degradation",
        "endpoints": list(DEGRADATION_ENDPOINTS),
        "selection": "most_specific",
        "tables": tables,
        "n_train_records": counts,
        "n_train_papers": len({r.get("paper_id") for r in rows}),
    }


# ---------------------------------------------------------------------- predicting
def _weighted_median(targets: list[tuple[float, float]]) -> float:
    ordered = sorted(targets)
    total = sum(weight for _, weight in ordered)
    acc = 0.0
    for label, weight in ordered:
        acc += weight
        if acc >= total / 2.0:
            return label
    return ordered[-1][0]


def weighted_greedy_cover(targets: list[tuple[float, float]], grid: list[float],
                          tolerance: float, n: int = 3) -> list[float]:
    """Pick n distinct grid points covering the most (weighted) remaining labels."""
    remaining = list(targets)
    chosen: list[float] = []
    while len(chosen) < n:
        center = _weighted_median(remaining) if remaining else 50.0
        best, best_key = None, None
        for point in grid:
            if point in chosen:
                continue
            gain = sum(w for label, w in remaining if abs(label - point) <= tolerance)
            key = (gain, -abs(point - center), -point)
            if best_key is None or key > best_key:
                best, best_key = point, key
        if best is None:
            break
        chosen.append(best)
        remaining = [(l, w) for l, w in remaining if abs(l - best) > tolerance]
    if len(chosen) < n:  # degenerate training labels: pad deterministically
        center = _weighted_median(targets) if targets else 50.0
        for point in sorted(grid, key=lambda p: (abs(p - center), p)):
            if point not in chosen:
                chosen.append(point)
            if len(chosen) == n:
                break
    return chosen[:n]


def predict_temperature(model: dict[str, Any], sample: dict[str, Any]) -> list[float]:
    cell = select_cell(model["tables"], sample)
    if not cell:
        return list(DEFAULT_ORDER)
    targets = [(float(label), count) for label, count in cell.items()]
    return weighted_greedy_cover(targets, list(model["grid"]),
                                 float(model["tolerance"]), 3)


def _predict_value(tables: dict[str, dict], sample: dict[str, Any],
                   low: float, high: float) -> float | None:
    cell = select_cell(tables, sample)
    if not cell:
        return None
    total, count = cell
    return min(high, max(low, total / count))


def predict_ph(model: dict[str, Any], sample: dict[str, Any]) -> float:
    value = _predict_value(model["tables"], sample, 0.0, 14.0)
    if value is None:  # cannot happen when the model was fit on at least one label
        return 7.0
    return float(value)


def fit_degradation_endpoint(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Fit one endpoint's lookup when the evaluator routes endpoints separately.

    The official task evaluator calls ``train`` once per endpoint and never exposes the
    endpoint as a feature. This keeps a single regression table per fit (and therefore
    per endpoint) without mixing mass loss, depolymerization or conversion labels.
    """
    rows = list(rows)
    return {
        "task": "degradation",
        "endpoints": ["endpoint"],
        "selection": "most_specific",
        "tables": {"endpoint": _fit_regression(rows, "degradation_percent")},
        "n_train_records": sum(
            1 for r in rows if r.get("degradation_percent") is not None),
        "n_train_papers": len({r.get("paper_id") for r in rows}),
    }


def predict_degradation_endpoint(model: dict[str, Any],
                                 sample: dict[str, Any]) -> float:
    value = _predict_value(model["tables"]["endpoint"], sample, 0.0, 100.0)
    return 0.0 if value is None else float(value)


def predict_degradation(model: dict[str, Any], sample: dict[str, Any],
                        endpoint: str | None = None) -> float | dict[str, float]:
    endpoints = [endpoint] if endpoint else list(model["endpoints"])
    out: dict[str, float] = {}
    for name in endpoints:
        if name not in model["tables"]:
            raise ValueError(f"unknown degradation endpoint {name!r}")
        value = _predict_value(model["tables"][name], sample, 0.0, 100.0)
        out[name] = 0.0 if value is None else float(value)
    return out[endpoint] if endpoint else out


# ------------------------------------------------------------------------ artifacts
def save_model(path: Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        json.dump(payload, fh, separators=(",", ":"))


def load_model(path: Path) -> dict[str, Any]:
    with gzip.open(Path(path), "rt", encoding="utf-8") as fh:
        return json.load(fh)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_manifest(model_dir: Path, *, source: str | None = None) -> dict[str, Any]:
    model_dir = Path(model_dir)
    files = {
        path.relative_to(model_dir).as_posix(): {
            "sha256": file_sha256(path), "bytes": path.stat().st_size,
        }
        for path in sorted(model_dir.rglob("*"))
        if path.is_file() and path.name != "manifest.json"
    }
    manifest = {
        "kind": "trained_model_artifacts",
        "source": source,
        "files": files,
    }
    (model_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
