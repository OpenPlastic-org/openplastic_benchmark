"""Validation of submissions and of their predictions.

Two jobs: check a submission directory is well formed before anything is executed, and
check every prediction a model returns before it reaches the metrics.
"""
from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path
from typing import Any, Sequence

REQUIRED_FILES = ["model.py", "metadata.json", "README.md"]
REQUIRED_METADATA = ["name", "version", "author", "description",
                     "external_data", "pretrained_models", "license"]
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ._+-]{0,63}$")


class ValidationError(Exception):
    pass


def validate_structure(path: Path) -> list[str]:
    notes = []
    if not path.is_dir():
        raise ValidationError(f"{path} is not a directory")
    for f in REQUIRED_FILES:
        if not (path / f).exists():
            raise ValidationError(f"{path.name}: missing required file {f}")
    if not (path / "requirements.txt").exists():
        notes.append("no requirements.txt; assuming the base environment is enough")
    return notes


def validate_metadata(path: Path) -> dict[str, Any]:
    try:
        meta = json.loads((path / "metadata.json").read_text())
    except json.JSONDecodeError as exc:
        raise ValidationError(f"{path.name}: metadata.json is not valid JSON: {exc}")
    for key in REQUIRED_METADATA:
        if key not in meta:
            raise ValidationError(f"{path.name}: metadata.json is missing '{key}'")
    if not isinstance(meta["name"], str) or not NAME_RE.match(meta["name"]):
        raise ValidationError(f"{path.name}: 'name' must match {NAME_RE.pattern}")
    for key in ("external_data", "pretrained_models"):
        if not isinstance(meta[key], list):
            raise ValidationError(f"{path.name}: '{key}' must be a list (use [] if none)")
    return meta


def load_model_module(path: Path):
    """Import a submission's model.py under a private name."""
    spec = importlib.util.spec_from_file_location(
        f"openplastic_submission_{path.name}", path / "model.py")
    if spec is None or spec.loader is None:
        raise ValidationError(f"{path.name}: cannot import model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for fn in ("train", "predict"):
        if not callable(getattr(module, fn, None)):
            raise ValidationError(f"{path.name}: model.py must define {fn}()")
    return module


def validate_prediction(pred: Any, grid: Sequence[float], n: int,
                        tmin: float, tmax: float, require_distinct: bool,
                        where: str = "") -> list[float]:
    """Check one model output and return it as plain floats."""
    tag = f" ({where})" if where else ""
    if isinstance(pred, (str, bytes)) or not isinstance(pred, Sequence):
        raise ValidationError(f"prediction must be a sequence of {n} temperatures{tag}, "
                              f"got {type(pred).__name__}")
    if len(pred) != n:
        raise ValidationError(f"expected exactly {n} temperatures, got {len(pred)}{tag}")
    out: list[float] = []
    for v in pred:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValidationError(f"temperature {v!r} is not a number{tag}")
        v = float(v)
        if v != v or v in (float("inf"), float("-inf")):
            raise ValidationError(f"temperature {v} is not finite{tag}")
        if not tmin <= v <= tmax:
            raise ValidationError(f"temperature {v} outside [{tmin}, {tmax}]{tag}")
        if grid and v not in set(float(g) for g in grid):
            raise ValidationError(f"temperature {v} is not on the configured grid{tag}")
        out.append(v)
    if require_distinct and len(set(out)) != n:
        raise ValidationError(f"the {n} temperatures must be distinct, got {out}{tag}")
    return out


def validate_sample_is_clean(sample: dict[str, Any], outcome_fields) -> None:
    """Guard against the evaluator ever handing a label to a model."""
    leaked = sorted(set(sample) & set(outcome_fields))
    if leaked:
        raise ValidationError(f"prediction input carries outcome fields: {leaked}")
