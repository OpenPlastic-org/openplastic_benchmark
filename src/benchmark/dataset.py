"""Loading the benchmark datasets, and stripping labels out of prediction inputs."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

ROOT = Path(__file__).resolve().parents[2]

# Fields a model must never see at prediction time: the answer, anything derived from
# the answer, and identifiers that would let a model look the answer up.
OUTCOME_FIELDS = frozenset({
    "best_temperature", "tested_temperatures", "label_source",
    "preferred", "comparison_weight",
})
IDENTIFIER_FIELDS = frozenset({"id", "paper_id", "doi", "paper_year", "experiment_id"})


@dataclass(frozen=True)
class Record:
    """One benchmark record. `raw` keeps the original parsed JSON object."""
    raw: dict[str, Any]

    @property
    def id(self) -> str:
        return self.raw["id"]

    @property
    def paper_id(self) -> str:
        return self.raw["paper_id"]

    @property
    def features(self) -> dict[str, Any]:
        return self.raw.get("features", {})

    def get(self, key: str, default: Any = None) -> Any:
        return self.raw.get(key, default)

    def __getitem__(self, key: str) -> Any:
        return self.raw[key]


@dataclass
class Dataset:
    version: str
    optimal: list[Record] = field(default_factory=list)
    pairs: list[Record] = field(default_factory=list)
    schema: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def papers(self) -> set[str]:
        return {r.paper_id for r in self.optimal} | {r.paper_id for r in self.pairs}


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with open(path) as fh:
        for n, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path.name} line {n}: {exc}") from exc


def load_dataset(version: str = "v1.0.1", root: Path | None = None) -> Dataset:
    base = (root or ROOT) / "data" / "dataset" / version
    if not base.exists():
        raise FileNotFoundError(f"no dataset version at {base}")
    opt = [Record(r) for r in read_jsonl(base / "optimal_temperature.jsonl")]
    prs = [Record(r) for r in read_jsonl(base / "temperature_pairs.jsonl")]
    schema = json.loads((base / "feature_schema.json").read_text())
    meta_path = base / "metadata.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    return Dataset(version=version, optimal=opt, pairs=prs, schema=schema, metadata=meta)


def load_embeddings(root: Path | None = None):
    """Precomputed ESM-2 components, indexed by enzyme_id. Requires pandas."""
    import pandas as pd
    path = (root or ROOT) / "data" / "features" / "enzyme_embeddings.parquet"
    return pd.read_parquet(path).set_index("enzyme_id") if path.exists() else None


def to_prediction_sample(record: Record, keep_sequence: bool = True) -> dict[str, Any]:
    """The view of a record a model is allowed to see.

    Drops the target, anything derived from it, and the source identifiers. `enzyme_id`
    survives because it is the join key for the published embedding table; it carries no
    information about the answer beyond the enzyme's identity, which is a legitimate
    input.
    """
    out = {k: v for k, v in record.raw.items()
           if k not in OUTCOME_FIELDS and k not in IDENTIFIER_FIELDS}
    if not keep_sequence:
        out.pop("enzyme_sequence", None)
    out["features"] = dict(record.features)
    return out


def training_view(records: list[Record]) -> list[dict[str, Any]]:
    """Training records keep their labels; paper_id stays so models can group internally."""
    return [dict(r.raw) for r in records]
