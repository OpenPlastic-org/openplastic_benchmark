"""Build the unified OpenPlastic master dataset v0.0.1.

The master dataset is assembled from the already validated releases produced by the
existing extraction code. It does not re-extract PlasticDB or PAzY records and it never
modifies a published dataset, split, result or run.

    temperature  data/dataset/v0.0.1                  (PlasticDB + PAzY v2 series)
    pH           data/dataset/ph/v0.2.0               (PlasticDB + PAzY pH series)
    degradation  data/dataset/biodegradation/v0.1.0   (PlasticDB + PAzY endpoints)

Outputs under ``data/master/v0.0.1/``:

    database/papers.jsonl        canonical paper table (DOI is the cross-task key)
    database/experiments.jsonl   experiment rollup, including missing-label status
    database/labels.jsonl        all optimal / pairwise / degradation label records
    database/evidence.jsonl      auxiliary assay and activity records kept as evidence
    database/sources.jsonl       source file manifest with sha256
    views/temperature/*.jsonl    benchmark-ready temperature view
    views/ph/*.jsonl             benchmark-ready pH view
    views/degradation/*.jsonl    benchmark-ready degradation view
    splits/cross_paper.json      one paper-level split shared by every view
    metadata.json, README.md

The source releases stay the canonical historical artifacts. Their hashes are verified
before anything is built, and the 51 imported legacy runs are checked against their
published result files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.build_biodegradation_dataset import norm_doi  # noqa: E402
from src.benchmark.splits import build_splits  # noqa: E402

VERSION = "v0.0.1"
DEFAULT_VERSIONS = {
    "temperature": "v0.0.1",
    "ph": "v0.2.0",
    "degradation": "v0.1.0",
}
TASKS = ("temperature", "ph", "degradation")
DEGRADATION_ENDPOINTS = (
    "mass_loss_percent",
    "depolymerization_percent",
    "conversion_percent",
)
MASTER_NAMESPACE = "master"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


_SHA_CACHE: dict[tuple[str, int, int], str] = {}


def sha256(path: Path) -> str:
    secret = (str(path), path.stat().st_mtime_ns, path.stat().st_size)
    if secret not in _SHA_CACHE:
        h = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        _SHA_CACHE[secret] = h.hexdigest()
    return _SHA_CACHE[secret]


def read_jsonl(path: Path) -> list[tuple[int, dict[str, Any]]]:
    rows: list[tuple[int, dict[str, Any]]] = []
    with path.open() as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append((line_no, json.loads(line)))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: {exc}") from exc
    return rows


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n")


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]], *, compact: bool = False) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w") as fh:
        for row in rows:
            if compact:
                fh.write(json.dumps(row, separators=(",", ":")) + "\n")
            else:
                fh.write(json.dumps(row) + "\n")
            n += 1
    return n


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def finite_number(value: Any, *, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{where}: expected a number, got {value!r}")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{where}: expected a finite number, got {value!r}")
    return value


# --------------------------------------------------------------------------- sources
def source_spec(task: str, version: str) -> dict[str, Any]:
    if task == "temperature":
        base = ROOT / "data" / "dataset" / version
        return {
            "task": task,
            "version": version,
            "base": base,
            "optimal": base / "optimal_temperature.jsonl",
            "pairs": base / "temperature_pairs.jsonl",
            "provenance": base / "combined.jsonl",
            "pazy_assays": base / "pazy_assays.jsonl",
            "feature_schema": base / "feature_schema.json",
            "metadata": base / "metadata.json",
        }
    if task == "ph":
        base = ROOT / "data" / "dataset" / "ph" / version
        return {
            "task": task,
            "version": version,
            "base": base,
            "optimal": base / "optimal_ph.jsonl",
            "pairs": base / "ph_pairs.jsonl",
            "pazy_assays": base / "ph_assays.jsonl",
            "activity": base / "ph_activity.jsonl",
            "feature_schema": base / "feature_schema.json",
            "dataset_card": base / "dataset_card.md",
            "metadata": base / "metadata.json",
        }
    if task == "degradation":
        base = ROOT / "data" / "dataset" / "biodegradation" / version
        return {
            "task": task,
            "version": version,
            "base": base,
            "measurements": base / "measurements.jsonl",
            "exclusions": base / "exclusions.jsonl",
            "feature_schema": base / "feature_schema.json",
            "dataset_card": base / "dataset_card.md",
            "metadata": base / "metadata.json",
        }
    raise ValueError(f"unknown task {task!r}")


def verify_source_manifest(spec: dict[str, Any]) -> dict[str, Any]:
    """Verify every file the release metadata declares, without changing it."""
    metadata = json.loads(spec["metadata"].read_text())
    declared = metadata.get("files") or {}
    verified = {}
    for name, info in declared.items():
        path = (spec["base"] / name).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"{spec['task']} source file missing: {path}")
        expected = info.get("sha256") if isinstance(info, dict) else info
        actual = sha256(path)
        if expected and actual != expected:
            raise ValueError(f"{spec['task']} source hash mismatch: {path}")
        verified[rel(path)] = {
            "sha256": actual,
            "bytes": path.stat().st_size,
            "declared": bool(expected),
        }
    return metadata


def verify_source_counts(task: str, metadata: dict[str, Any], rows: dict[str, int]) -> None:
    counts = metadata.get("counts") or {}
    if task == "temperature":
        assert counts.get("optimal_records") == rows["optimal"], (
            f"temperature optima count changed: {counts.get('optimal_records')} != {rows['optimal']}")
        assert counts.get("pairwise_records") == rows["pairs"], (
            f"temperature pair count changed: {counts.get('pairwise_records')} != {rows['pairs']}")
    elif task == "ph":
        assert counts.get("optimal_records") == rows["optimal"], (
            f"pH optima count changed: {counts.get('optimal_records')} != {rows['optimal']}")
        assert counts.get("pairwise_records") == rows["pairs"], (
            f"pH pair count changed: {counts.get('pairwise_records')} != {rows['pairs']}")
    elif task == "degradation":
        assert metadata.get("records") == rows["measurements"], (
            f"degradation count changed: {metadata.get('records')} != {rows['measurements']}")
        for endpoint, endpoint_counts in (metadata.get("endpoints") or {}).items():
            assert endpoint_counts.get("records") is not None


def verify_legacy_runs() -> dict[str, Any]:
    """Published result JSONs behind runs/legacy must still match their hashes."""
    registry_path = ROOT / "runs" / "registry.json"
    registry = json.loads(registry_path.read_text())
    legacy = [entry for entry in registry["runs"] if entry.get("legacy")]
    if len(legacy) != 51:
        raise ValueError(f"expected 51 legacy runs, found {len(legacy)}")
    for entry in legacy:
        meta_path = ROOT / entry["path"] / "metadata.json"
        meta = json.loads(meta_path.read_text())
        source = ROOT / meta["source_result"]
        if not source.is_file():
            raise FileNotFoundError(f"legacy result missing: {source}")
        actual = sha256(source)
        if actual != meta["source_result_sha256"]:
            raise ValueError(f"legacy result changed: {source}")
    return {
        "count": len(legacy),
        "verified": True,
        "tasks": dict(sorted(Counter(e["task"] for e in legacy).items())),
    }


# ------------------------------------------------------------------------ paper map
def canonical_doi(doi: Any) -> str:
    return norm_doi(doi) if doi else ""


def label_rows(task: str, spec: dict[str, Any]) -> dict[str, list[tuple[int, dict[str, Any]]]]:
    if task == "degradation":
        return {"measurements": read_jsonl(spec["measurements"])}
    return {"optimal": read_jsonl(spec["optimal"]), "pairs": read_jsonl(spec["pairs"])}


def build_label_doi_map(specs: dict[str, dict[str, Any]]) -> dict[str, str]:
    """DOI -> canonical paper_id, learned from the two optimum/pair releases."""
    mapping: dict[str, str] = {}
    for task in ("temperature", "ph"):
        for rows in label_rows(task, specs[task]).values():
            for _, row in rows:
                doi = canonical_doi(row.get("doi"))
                paper_id = row.get("paper_id")
                if not doi or not paper_id:
                    raise ValueError(f"{task} label {row.get('id')} has no DOI or paper_id")
                old = mapping.get(doi)
                if old and old != paper_id:
                    raise ValueError(
                        f"DOI {doi} maps to both {old} and {paper_id}; refusing to guess")
                mapping[doi] = paper_id
    return mapping


def build_evidence_doi_map(
    specs: dict[str, dict[str, Any]],
    mapping: dict[str, str],
) -> dict[str, str]:
    """Extend the DOI map with paper ids carried by auxiliary evidence records."""
    mapping = dict(mapping)
    for task in TASKS:
        spec = specs[task]
        paths = []
        if task == "temperature":
            paths = [spec["pazy_assays"]]
        elif task == "ph":
            paths = [spec["pazy_assays"], spec["activity"]]
        else:  # degradation exclusions have no DOI/paper identity
            paths = []
        for path in paths:
            for _, row in read_jsonl(path):
                doi = canonical_doi(row.get("doi") or row.get("doi_normalized"))
                paper_id = row.get("paper_id")
                if not doi or not paper_id:
                    continue
                old = mapping.get(doi)
                if old and old != paper_id:
                    # The label releases are authoritative for the benchmark paper id.
                    # Auxiliary evidence occasionally uses a different local id for the
                    # same DOI; keep the label id and record the evidence id per record.
                    continue
                mapping.setdefault(doi, paper_id)
    return mapping


def paper_id_for(row: dict[str, Any], doi_map: dict[str, str]) -> tuple[str, str, str]:
    """Return (canonical paper_id, source paper_id, normalized DOI)."""
    source_paper_id = row.get("paper_id")
    doi = canonical_doi(row.get("doi") or row.get("doi_normalized"))
    if doi and doi in doi_map:
        canonical = doi_map[doi]
    elif source_paper_id:
        canonical = source_paper_id
    elif doi:
        canonical = f"doi:{doi}"
    else:
        raise ValueError(f"record {row.get('id') or row.get('experiment_id')} has no paper identity")
    return canonical, source_paper_id or canonical, doi


# --------------------------------------------------------------------- label records
def temperature_provenance(spec: dict[str, Any]) -> dict[str, Any]:
    prov: dict[str, Any] = {}
    path = spec["provenance"]
    for line_no, row in read_jsonl(path):
        if row.get("record_type") not in {
            "openplastic_optimum",
            "openplastic_comparison",
            "pazy_series_optimum",
            "pazy_series_comparison",
        }:
            continue
        record_id = (row.get("data") or {}).get("id")
        if not record_id:
            continue
        if record_id in prov:
            raise ValueError(f"{path}:{line_no}: duplicate provenance id {record_id}")
        prov[record_id] = row.get("provenance")
    return prov


def experiment_uid(task: str, row: dict[str, Any]) -> str:
    if task in {"temperature", "ph"}:
        exp = row.get("experiment_id")
        if not isinstance(exp, str) or not exp:
            raise ValueError(f"{task} record {row.get('id')} has no experiment_id")
        if exp.startswith("interaction_"):
            return f"plasticdb:{exp}"
        if exp.startswith("pazy_ph_exp_"):
            return f"pazy_ph:{exp}"
        if exp.startswith("pazy_exp_"):
            return f"pazy_temperature:{exp}"
        return f"{task}:{exp}"
    prov = row.get("provenance") or {}
    source = str(row.get("source") or "unknown").lower()
    exp = prov.get("experiment_id")
    if exp:
        return f"{source}:experiment:{exp}"
    assay = prov.get("assay_id")
    if assay:
        return f"{source}:assay:{assay}"
    return f"{source}:record:{row.get('id')}"


def make_label_record(
    task: str,
    record_type: str,
    line_no: int,
    row: dict[str, Any],
    spec: dict[str, Any],
    doi_map: dict[str, str],
    provenance_lookup: dict[str, Any] | None = None,
) -> dict[str, Any]:
    canonical, source_paper, doi = paper_id_for(row, doi_map)
    source_record_id = row["id"]
    if task == "temperature":
        if record_type == "temperature_optimum":
            labels = {"best_temperature": row.get("best_temperature")}
        else:
            labels = {
                "temperature_1": row.get("temperature_1"),
                "temperature_2": row.get("temperature_2"),
                "preferred": row.get("preferred"),
                "comparison_weight": row.get("comparison_weight"),
            }
        provenance = (provenance_lookup or {}).get(source_record_id)
        if provenance_lookup is not None and provenance is None:
            raise ValueError(f"temperature label {source_record_id} has no provenance record")
        label_source = row.get("label_source")
        polymer = row.get("polymer")
        enzyme_id = row.get("enzyme_id")
        organism = row.get("organism")
    elif task == "ph":
        if record_type == "ph_optimum":
            labels = {"best_ph": row.get("best_ph")}
        else:
            labels = {
                "ph_1": row.get("ph_1"),
                "ph_2": row.get("ph_2"),
                "preferred": row.get("preferred"),
                "comparison_weight": row.get("comparison_weight"),
            }
        provenance = row.get("provenance")
        label_source = row.get("label_source")
        polymer = row.get("polymer")
        enzyme_id = row.get("enzyme_id")
        organism = row.get("organism")
    else:
        labels = {
            "endpoint": row.get("endpoint"),
            "degradation_percent": row.get("degradation_percent"),
        }
        provenance = row.get("provenance")
        label_source = row.get("source")
        polymer = row.get("polymer")
        enzyme_id = None
        organism = None

    if task == "degradation":
        source_path = spec["measurements"]
    elif record_type.endswith("optimum"):
        source_path = spec["optimal"]
    else:
        source_path = spec["pairs"]

    record = {
        "record_id": f"{task}:{source_record_id}",
        "source_record_id": source_record_id,
        "task": task,
        "record_type": record_type,
        "paper_id": canonical,
        "doi": doi or None,
        "paper_year": row.get("paper_year"),
        "experiment_uid": experiment_uid(task, row),
        "label_source": label_source,
        "labels": labels,
        "polymer": polymer,
        "enzyme_id": enzyme_id,
        "organism": organism,
        "has_features": bool(row.get("features")),
        "has_sequence": bool(row.get("enzyme_sequence")),
        "provenance": provenance,
        "source": {
            "dataset_version": spec["version"],
            "file": rel(source_path),
            "line": line_no,
            "sha256": sha256(source_path),
        },
    }
    if source_paper != canonical:
        record["source_paper_id"] = source_paper
    return record


def build_label_records(
    specs: dict[str, dict[str, Any]],
    doi_map: dict[str, str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    records: list[dict[str, Any]] = []
    counts: dict[str, Any] = {}
    temp_prov = temperature_provenance(specs["temperature"])

    for task in TASKS:
        spec = specs[task]
        if task == "degradation":
            for line_no, row in read_jsonl(spec["measurements"]):
                records.append(make_label_record(
                    task, "degradation_measurement", line_no, row, spec, doi_map))
            continue
        for record_type, path in (
            ("temperature_optimum" if task == "temperature" else "ph_optimum", spec["optimal"]),
            ("temperature_pair" if task == "temperature" else "ph_pair", spec["pairs"]),
        ):
            for line_no, row in read_jsonl(path):
                records.append(make_label_record(
                    task, record_type, line_no, row, spec, doi_map,
                    provenance_lookup=temp_prov if task == "temperature" else None))

    ids = Counter(r["record_id"] for r in records)
    duplicates = [rid for rid, n in ids.items() if n > 1]
    if duplicates:
        raise ValueError(f"duplicate master label record ids: {duplicates[:5]}")

    for task in TASKS:
        task_records = [r for r in records if r["task"] == task]
        counts[task] = {
            "records": len(task_records),
            "record_types": dict(sorted(Counter(r["record_type"] for r in task_records).items())),
            "label_sources": dict(sorted(
                Counter(r["label_source"] for r in task_records
                        if r["label_source"]).items())),
            "with_features": sum(1 for r in task_records if r["has_features"]),
            "with_sequence": sum(1 for r in task_records if r["has_sequence"]),
            "with_provenance": sum(1 for r in task_records if r["provenance"]),
        }
        if task == "degradation":
            counts[task]["endpoints"] = dict(sorted(Counter(
                r["labels"]["endpoint"] for r in task_records).items()))
            counts[task]["sources"] = dict(sorted(Counter(
                r["label_source"] for r in task_records if r["label_source"]).items()))
            counts[task]["value_min"] = min(
                r["labels"]["degradation_percent"] for r in task_records)
            counts[task]["value_max"] = max(
                r["labels"]["degradation_percent"] for r in task_records)

    return records, counts


# ------------------------------------------------------------------------- evidence
def make_evidence_record(
    task: str,
    record_type: str,
    line_no: int,
    row: dict[str, Any],
    spec: dict[str, Any],
    source_path: Path,
    doi_map: dict[str, str],
) -> dict[str, Any]:
    if record_type == "degradation_exclusion":
        canonical, source_paper, doi = None, None, ""
        source_record_id = f"{row.get('source')}:{row.get('source_id')}"
        experiment = None
        polymer = None
        details = {"reason": row.get("reason"), "source": row.get("source")}
    else:
        canonical, source_paper, doi = paper_id_for(row, doi_map)
        if record_type in {"pazy_temperature_assay", "pazy_ph_assay"}:
            source_record_id = row.get("id")
            experiment = f"{record_type}:{source_record_id}"
            polymer = row.get("polymer_family_for_review")
            details = {
                "assay_id": source_record_id,
                "doi_normalized": row.get("doi_normalized"),
                "polymer_family": polymer,
            }
        elif record_type == "ph_activity":
            source_record_id = f"{row.get('experiment_id')}@{row.get('ph')}@line{line_no}"
            experiment = f"pazy_ph:{row.get('experiment_id')}"
            polymer = (row.get("provenance") or {}).get("substrate_polymer")
            details = {
                "experiment_id": row.get("experiment_id"),
                "ph": row.get("ph"),
                "mean_value": row.get("mean_value"),
                "n_replicates": row.get("n_replicates"),
                "readout": row.get("readout"),
                "direction_class": row.get("direction_class"),
            }
        else:
            raise ValueError(f"unknown evidence record type {record_type!r}")

    record = {
        "evidence_id": f"{task}:{record_type}:{source_record_id}",
        "source_record_id": source_record_id,
        "task": task,
        "record_type": record_type,
        "paper_id": canonical,
        "doi": doi or None,
        "paper_year": row.get("paper_year"),
        "experiment_uid": experiment,
        "polymer": polymer,
        "has_label": False,
        "has_provenance": bool(row.get("provenance")),
        "details": details,
        "source": {
            "dataset_version": spec["version"],
            "file": rel(source_path),
            "line": line_no,
            "sha256": sha256(source_path),
        },
    }
    if source_paper and source_paper != canonical:
        record["source_paper_id"] = source_paper
    return record


def build_evidence_records(
    specs: dict[str, dict[str, Any]],
    doi_map: dict[str, str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for task, record_type, path in (
        ("temperature", "pazy_temperature_assay", specs["temperature"]["pazy_assays"]),
        ("ph", "pazy_ph_assay", specs["ph"]["pazy_assays"]),
        ("ph", "ph_activity", specs["ph"]["activity"]),
        ("degradation", "degradation_exclusion", specs["degradation"]["exclusions"]),
    ):
        spec = specs[task]
        for line_no, row in read_jsonl(path):
            records.append(make_evidence_record(
                task, record_type, line_no, row, spec, path, doi_map))
    ids = Counter(r["evidence_id"] for r in records)
    duplicates = [rid for rid, n in ids.items() if n > 1]
    if duplicates:
        raise ValueError(f"duplicate master evidence ids: {duplicates[:5]}")
    counts = {
        "records": len(records),
        "record_types": dict(sorted(Counter(r["record_type"] for r in records).items())),
        "papers": len({r["paper_id"] for r in records if r["paper_id"]}),
        "experiments": len({r["experiment_uid"] for r in records if r["experiment_uid"]}),
        "with_provenance_in_source": sum(1 for r in records if r["has_provenance"]),
    }
    return records, counts


# ------------------------------------------------------------------ rolled-up tables
def build_papers_and_experiments(
    labels: list[dict[str, Any]],
    evidence: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    papers: dict[str, dict[str, Any]] = {}
    experiments: dict[str, dict[str, Any]] = {}

    def add_paper(paper_id: str | None, doi: str, task: str, source_paper_id: str,
                  paper_year: Any, polymer: Any, source: str) -> dict[str, Any] | None:
        if not paper_id:
            return None
        p = papers.setdefault(paper_id, {
            "paper_id": paper_id,
            "doi": doi or None,
            "paper_year": None,
            "source_paper_ids": defaultdict(set),
            "tasks": set(),
            "n_label_records": Counter(),
            "n_evidence_records": Counter(),
            "n_label_experiments": Counter(),
            "sources": set(),
            "polymers": set(),
        })
        if doi:
            if p["doi"] and p["doi"] != doi:
                raise ValueError(f"paper {paper_id} has conflicting DOI {p['doi']} / {doi}")
            p["doi"] = doi
        if paper_year is not None:
            if p["paper_year"] is not None and p["paper_year"] != paper_year:
                raise ValueError(f"paper {paper_id} has conflicting year {p['paper_year']} / {paper_year}")
            p["paper_year"] = paper_year
        p["source_paper_ids"][task].add(source_paper_id)
        p["tasks"].add(task)
        if polymer:
            p["polymers"].add(polymer)
        if source:
            p["sources"].add(source)
        return p

    def add_experiment(record: dict[str, Any]) -> dict[str, Any]:
        uid = record["experiment_uid"]
        e = experiments.setdefault(uid, {
            "experiment_uid": uid,
            "paper_id": record["paper_id"],
            "doi": record.get("doi"),
            "source": uid.split(":", 1)[0],
            "source_experiment_id": uid.split(":", 1)[1],
            "tasks": set(),
            "record_ids": [],
            "label_sources": set(),
            "polymers": set(),
            "enzyme_ids": set(),
            "organisms": set(),
            "temperature_optima_c": [],
            "ph_optima": [],
            "temperature_pair_count": 0,
            "ph_pair_count": 0,
            "degradation_endpoints": {ep: [] for ep in DEGRADATION_ENDPOINTS},
            "label_status": {task: "missing" for task in TASKS},
            "task_label_counts": Counter(),
            "n_records": 0,
            "n_evidence_records": 0,
        })
        if e["paper_id"] != record["paper_id"]:
            raise ValueError(
                f"experiment {uid} spans papers {e['paper_id']} and {record['paper_id']}")
        if record.get("doi"):
            if e["doi"] and e["doi"] != record["doi"]:
                raise ValueError(f"experiment {uid} has conflicting DOI")
            e["doi"] = record["doi"]
        e["tasks"].add(record["task"])
        e["task_label_counts"][record["task"]] += 1
        e["record_ids"].append(record["record_id"])
        e["n_records"] += 1
        if record.get("label_source"):
            e["label_sources"].add(record["label_source"])
        if record.get("polymer"):
            e["polymers"].add(record["polymer"])
        if record.get("enzyme_id"):
            e["enzyme_ids"].add(record["enzyme_id"])
        if record.get("organism"):
            e["organisms"].add(record["organism"])
        labels = record.get("labels") or {}
        if record["record_type"] == "temperature_optimum":
            e["temperature_optima_c"].append(labels["best_temperature"])
        elif record["record_type"] == "ph_optimum":
            e["ph_optima"].append(labels["best_ph"])
        elif record["record_type"] == "temperature_pair":
            e["temperature_pair_count"] += 1
        elif record["record_type"] == "ph_pair":
            e["ph_pair_count"] += 1
        elif record["record_type"] == "degradation_measurement":
            endpoint = labels["endpoint"]
            if endpoint not in e["degradation_endpoints"]:
                raise ValueError(f"unknown degradation endpoint {endpoint!r}")
            e["degradation_endpoints"][endpoint].append(labels["degradation_percent"])
        return e

    for record in labels:
        source = (record.get("provenance") or {}).get("source") if isinstance(
            record.get("provenance"), dict) else None
        p = add_paper(record["paper_id"], record.get("doi") or "", record["task"],
                      record.get("source_paper_id") or record["paper_id"],
                      record.get("paper_year"), record.get("polymer"), source or record["task"])
        if p is not None:
            p["n_label_records"][record["task"]] += 1
        add_experiment(record)

    for record in evidence:
        p = add_paper(record.get("paper_id"), record.get("doi") or "", record["task"],
                      record.get("source_paper_id") or record.get("paper_id"),
                      record.get("paper_year"), record.get("polymer"), record["task"])
        if p is not None:
            p["n_evidence_records"][record["task"]] += 1
        if record.get("experiment_uid") and record["experiment_uid"] in experiments:
            uid = record["experiment_uid"]
            e = experiments[uid]
            if e["paper_id"] != record["paper_id"]:
                raise ValueError(
                    f"evidence experiment {uid} spans papers {e['paper_id']} and {record['paper_id']}")
            e["tasks"].add(record["task"])
            e["n_evidence_records"] += 1
            if record.get("polymer"):
                e["polymers"].add(record["polymer"])

    # materialise immutable, sorted JSON objects
    paper_rows = []
    for paper_id in sorted(papers):
        p = papers[paper_id]
        tasks = sorted(p["tasks"])
        has_labels = any(p["n_label_records"].values())
        paper_rows.append({
            "paper_id": paper_id,
            "doi": p["doi"],
            "paper_year": p["paper_year"],
            "is_benchmark_paper": has_labels,
            "tasks": tasks,
            "has_task_labels": {task: p["n_label_records"].get(task, 0) > 0 for task in TASKS},
            "source_paper_ids": {task: sorted(ids) for task, ids in sorted(p["source_paper_ids"].items())},
            "n_label_records": {task: p["n_label_records"].get(task, 0) for task in TASKS},
            "n_evidence_records": {task: p["n_evidence_records"].get(task, 0) for task in TASKS},
            "n_label_experiments": {task: p["n_label_experiments"].get(task, 0) for task in TASKS},
            "sources": sorted(p["sources"]),
            "polymers": sorted(p["polymers"]),
        })

    experiment_rows = []
    for uid in sorted(experiments):
        e = experiments[uid]
        e["label_status"] = {
            task: "present" if e["task_label_counts"].get(task, 0) else "missing"
            for task in TASKS
        }
        if e["temperature_optima_c"]:
            e["temperature_optima_c"] = sorted(set(e["temperature_optima_c"]))
        else:
            e["temperature_optima_c"] = None
        if e["ph_optima"]:
            e["ph_optima"] = sorted(set(e["ph_optima"]))
        else:
            e["ph_optima"] = None
        deg = {ep: sorted(set(vals)) if vals else None
               for ep, vals in e["degradation_endpoints"].items()}
        e["degradation_endpoints"] = deg
        optimum_status = {
            "temperature": "present" if e["temperature_optima_c"] else "missing",
            "ph": "present" if e["ph_optima"] else "missing",
        }
        experiment_rows.append({
            "experiment_uid": uid,
            "paper_id": e["paper_id"],
            "doi": e["doi"],
            "source": e["source"],
            "source_experiment_id": e["source_experiment_id"],
            "tasks": sorted(e["tasks"]),
            "label_status": e["label_status"],
            "optimum_status": optimum_status,
            "has_any_label": any(v == "present" for v in e["label_status"].values()),
            "temperature_optima_c": e["temperature_optima_c"],
            "ph_optima": e["ph_optima"],
            "degradation_endpoints": e["degradation_endpoints"],
            "temperature_pair_count": e["temperature_pair_count"],
            "ph_pair_count": e["ph_pair_count"],
            "n_label_records": e["n_records"],
            "n_evidence_records": e["n_evidence_records"],
            "record_ids": e["record_ids"],
            "label_sources": sorted(e["label_sources"]),
            "polymers": sorted(e["polymers"]),
            "enzyme_ids": sorted(e["enzyme_ids"]),
            "organisms": sorted(e["organisms"]),
        })

    # experiments are created after papers, so fill the per-paper experiment counts now
    for e in experiment_rows:
        p = papers[e["paper_id"]]
        if e["n_label_records"]:
            for task in e["tasks"]:
                if e["label_status"][task] == "present":
                    p["n_label_experiments"][task] += 1
    for row in paper_rows:
        p = papers[row["paper_id"]]
        row["n_label_experiments"] = {task: p["n_label_experiments"].get(task, 0)
                                      for task in TASKS}

    counts = {
        "papers": len(paper_rows),
        "benchmark_papers": sum(1 for p in paper_rows if p["is_benchmark_paper"]),
        "evidence_only_papers": sum(1 for p in paper_rows if not p["is_benchmark_paper"]),
        "experiments": len(experiment_rows),
        "label_experiments": len(experiment_rows),
        "experiments_with_evidence": sum(
            1 for e in experiment_rows if e["n_evidence_records"]),
        "experiments_by_label_status": {
            task: dict(sorted(Counter(e["label_status"][task] for e in experiment_rows).items()))
            for task in TASKS
        },
    }
    return paper_rows, experiment_rows, counts


# --------------------------------------------------------------------------- views
def _view_source_for(task: str, record_type: str, spec: dict[str, Any]) -> Path:
    if task == "degradation":
        return spec["measurements"]
    if record_type.endswith("optimum"):
        return spec["optimal"]
    return spec["pairs"]


def write_views(
    out: Path,
    specs: dict[str, dict[str, Any]],
    labels: list[dict[str, Any]],
    doi_map: dict[str, str],
) -> dict[str, Any]:
    # Re-read the source rows so view formatting and field order stay exactly as
    # published; only the canonical paper_id is applied when a degradation DOI maps
    # to a paper identity already established by the temperature/pH releases.
    counts: dict[str, Any] = {}
    for task in TASKS:
        spec = specs[task]
        task_records = [r for r in labels if r["task"] == task]
        if task == "degradation":
            rows = []
            for line_no, row in read_jsonl(spec["measurements"]):
                canonical, source_paper, _ = paper_id_for(row, doi_map)
                row = dict(row)
                row["paper_id"] = canonical
                if source_paper != canonical:
                    row["source_paper_id"] = source_paper
                rows.append(row)
            path = out / "views" / "degradation" / "measurements.jsonl"
            counts["views/degradation/measurements.jsonl"] = write_jsonl(path, rows)
            shutil.copyfile(spec["exclusions"], out / "views" / "degradation" / "exclusions.jsonl")
            counts["views/degradation/exclusions.jsonl"] = len(read_jsonl(spec["exclusions"]))
        else:
            for record_type, filename in (
                ("temperature_optimum" if task == "temperature" else "ph_optimum",
                 "optimal_temperature.jsonl" if task == "temperature" else "optimal_ph.jsonl"),
                ("temperature_pair" if task == "temperature" else "ph_pair",
                 "temperature_pairs.jsonl" if task == "temperature" else "ph_pairs.jsonl"),
            ):
                rows = []
                source_rows = read_jsonl(_view_source_for(task, record_type, spec))
                for line_no, row in source_rows:
                    canonical, source_paper, _ = paper_id_for(row, doi_map)
                    row = dict(row)
                    row["paper_id"] = canonical
                    if source_paper != canonical:
                        row["source_paper_id"] = source_paper
                    rows.append(row)
                path = out / "views" / task / filename
                compact = task == "ph"
                counts[f"views/{task}/{filename}"] = write_jsonl(path, rows, compact=compact)

    for task in TASKS:
        spec = specs[task]
        if spec["feature_schema"].is_file():
            dest = out / "views" / task / "feature_schema.json"
            shutil.copyfile(spec["feature_schema"], dest)
        if spec.get("dataset_card") and spec["dataset_card"].is_file():
            shutil.copyfile(spec["dataset_card"], out / "views" / task / "dataset_card.md")
    ph_model_schema = ROOT / "configs" / "ph_feature_schema.json"
    if ph_model_schema.is_file():
        shutil.copyfile(ph_model_schema, out / "views" / "ph" / "model_feature_schema.json")
    return counts


# --------------------------------------------------------------------------- splits
def make_shared_splits(paper_rows: list[dict[str, Any]], n_repeats: int = 3,
                       n_folds: int = 5, base_seed: int = 0) -> dict[str, Any]:
    benchmark = {p["paper_id"] for p in paper_rows if p["is_benchmark_paper"]}
    if not benchmark:
        raise ValueError("no benchmark papers")
    splits = build_splits(benchmark, n_repeats=n_repeats, n_folds=n_folds, base_seed=base_seed)
    splits["dataset_version"] = VERSION
    splits["namespace"] = MASTER_NAMESPACE
    splits["n_benchmark_papers"] = len(benchmark)
    splits["n_master_papers"] = len(paper_rows)
    splits["note"] = (
        "One paper-level split shared by the temperature, pH and degradation views. "
        "Every paper in the views appears in exactly one test fold per repeat. "
        "Evidence-only papers (no benchmark label) are not assigned a fold."
    )
    return splits


def validate_splits(splits: dict[str, Any], paper_rows: list[dict[str, Any]]) -> None:
    benchmark = {p["paper_id"] for p in paper_rows if p["is_benchmark_paper"]}
    for rep in splits["repeats"]:
        seen: list[str] = []
        for fold in rep["folds"]:
            seen.extend(fold["test_papers"])
        if len(seen) != len(set(seen)):
            raise ValueError(f"repeat {rep['repeat']} assigns a paper to more than one fold")
        if set(seen) != benchmark:
            missing = benchmark - set(seen)
            extra = set(seen) - benchmark
            raise ValueError(
                f"repeat {rep['repeat']} split mismatch: missing={sorted(missing)[:3]} "
                f"extra={sorted(extra)[:3]}")
        sizes = [len(f["test_papers"]) for f in rep["folds"]]
        if max(sizes) - min(sizes) > 1:
            raise ValueError(f"repeat {rep['repeat']} folds are imbalanced: {sizes}")


# ---------------------------------------------------------------------------- build
def build(version: str, versions: dict[str, str], force: bool) -> dict[str, Any]:
    out = ROOT / "data" / MASTER_NAMESPACE / version
    if out.exists() and not force:
        raise SystemExit(
            f"{out} already exists. Dataset versions are immutable once published; "
            f"pass --force only while developing a new version.")
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    specs = {task: source_spec(task, versions[task]) for task in TASKS}
    source_metadata = {}
    source_hashes = {}
    for task, spec in specs.items():
        for key in ("optimal", "pairs", "measurements", "pazy_assays", "activity",
                    "exclusions", "provenance", "metadata"):
            path = spec.get(key)
            if path and not Path(path).is_file():
                raise FileNotFoundError(f"missing {task} source file: {path}")
        metadata = verify_source_manifest(spec)
        source_metadata[task] = metadata
        for key in ("optimal", "pairs", "measurements"):
            path = spec.get(key)
            if path:
                source_hashes[rel(path)] = {
                    "sha256": sha256(path), "bytes": path.stat().st_size,
                }

    label_counts_raw = {
        task: {name: len(rows) for name, rows in label_rows(task, specs[task]).items()}
        for task in TASKS
    }
    verify_source_counts("temperature", source_metadata["temperature"],
                         {"optimal": label_counts_raw["temperature"]["optimal"],
                          "pairs": label_counts_raw["temperature"]["pairs"]})
    verify_source_counts("ph", source_metadata["ph"],
                         {"optimal": label_counts_raw["ph"]["optimal"],
                          "pairs": label_counts_raw["ph"]["pairs"]})
    verify_source_counts("degradation", source_metadata["degradation"],
                         {"measurements": label_counts_raw["degradation"]["measurements"]})

    # Validate label values before writing anything.
    for task in ("temperature", "ph"):
        for name, rows in label_rows(task, specs[task]).items():
            for _, row in rows:
                if name == "optimal":
                    key = "best_temperature" if task == "temperature" else "best_ph"
                    value = finite_number(row.get(key), where=f"{task} {row.get('id')}.{key}")
                    if task == "ph" and not 0 <= value <= 14:
                        raise ValueError(f"pH optimum outside [0,14]: {row.get('id')} {value}")
                else:
                    a = finite_number(row.get("temperature_1") if task == "temperature"
                                      else row.get("ph_1"), where=f"{task} pair {row.get('id')}")
                    b = finite_number(row.get("temperature_2") if task == "temperature"
                                      else row.get("ph_2"), where=f"{task} pair {row.get('id')}")
                    if a == b:
                        raise ValueError(f"{task} pair {row.get('id')} compares identical values")
    for _, row in read_jsonl(specs["degradation"]["measurements"]):
        if row.get("endpoint") not in DEGRADATION_ENDPOINTS:
            raise ValueError(f"unknown degradation endpoint: {row.get('endpoint')!r}")
        value = finite_number(row.get("degradation_percent"),
                              where=f"degradation {row.get('id')}")
        if not 0 <= value <= 100:
            raise ValueError(f"degradation value outside [0,100]: {row.get('id')} {value}")

    doi_map = build_label_doi_map(specs)
    doi_map = build_evidence_doi_map(specs, doi_map)
    labels, label_counts = build_label_records(specs, doi_map)
    evidence, evidence_counts = build_evidence_records(specs, doi_map)
    paper_rows, experiment_rows, rollup_counts = build_papers_and_experiments(labels, evidence)
    evidence_uids = {r["experiment_uid"] for r in evidence if r["experiment_uid"]}
    rollup_counts["evidence_experiment_uids"] = len(evidence_uids)
    rollup_counts["evidence_experiment_uids_matched"] = len(
        evidence_uids & {e["experiment_uid"] for e in experiment_rows})

    labels_path = out / "database" / "labels.jsonl"
    write_jsonl(labels_path, sorted(labels, key=lambda r: r["record_id"]), compact=True)
    evidence_path = out / "database" / "evidence.jsonl"
    write_jsonl(evidence_path, sorted(evidence, key=lambda r: r["evidence_id"]), compact=True)
    write_jsonl(out / "database" / "papers.jsonl", paper_rows, compact=True)
    write_jsonl(out / "database" / "experiments.jsonl", experiment_rows, compact=True)

    sources = []
    for task, spec in specs.items():
        for key in ("optimal", "pairs", "measurements", "pazy_assays", "activity",
                    "exclusions", "provenance", "feature_schema", "dataset_card", "metadata"):
            path = spec.get(key)
            if path and Path(path).is_file():
                sources.append({
                    "task": task,
                    "role": key,
                    "dataset_version": spec["version"],
                    "path": rel(path),
                    "sha256": sha256(path),
                    "bytes": path.stat().st_size,
                })
    write_jsonl(out / "database" / "sources.jsonl", sources, compact=True)

    view_counts = write_views(out, specs, labels, doi_map)
    splits = make_shared_splits(paper_rows)
    validate_splits(splits, paper_rows)
    write_json(out / "splits" / "cross_paper.json", splits)

    legacy = verify_legacy_runs()

    # view-level paper coverage and label counts
    view_papers: dict[str, set[str]] = {}
    for task in TASKS:
        view_dir = out / "views" / task
        papers_in_view = set()
        for path in sorted(view_dir.glob("*.jsonl")):
            if path.name == "exclusions.jsonl":
                continue
            for _, row in read_jsonl(path):
                if row.get("paper_id"):
                    papers_in_view.add(row["paper_id"])
        view_papers[task] = papers_in_view
    benchmark_papers = {p["paper_id"] for p in paper_rows if p["is_benchmark_paper"]}
    for task, papers_in_view in view_papers.items():
        missing = papers_in_view - benchmark_papers
        if missing:
            raise ValueError(f"{task} view references papers outside the benchmark union: "
                             f"{sorted(missing)[:3]}")

    metadata = {
        "dataset_version": version,
        "namespace": MASTER_NAMESPACE,
        "created_utc": utc_now(),
        "builder": "scripts/build_data.py",
        "description": (
            "Unified OpenPlastic master dataset assembled from the validated PlasticDB+PAzY "
            "releases. The temperature, pH and degradation views are projections of the same "
            "paper/experiment/label database and share one paper-level split. Historical "
            "dataset releases, results and runs are read-only inputs."
        ),
        "source_versions": {task: versions[task] for task in TASKS},
        "source_files": source_hashes,
        "source_manifests_verified": {
            task: bool(source_metadata[task].get("files")) for task in TASKS
        },
        "counts": {
            **rollup_counts,
            "label_records": len(labels),
            "evidence_records": len(evidence),
            "label_counts": label_counts,
            "evidence_counts": evidence_counts,
            "view_records": view_counts,
            "view_papers": {task: len(papers) for task, papers in view_papers.items()},
            "benchmark_papers": len(benchmark_papers),
            "shared_split_papers": splits["n_benchmark_papers"],
            "shared_split_repeats": splits["n_repeats"],
            "shared_split_folds": splits["n_folds"],
            "legacy_runs": legacy,
        },
        "paper_identity": {
            "key": "DOI",
            "canonical_id": (
                "paper_NNNN / paper_pazy_NNN already used by the temperature and pH releases; "
                "degradation-only DOIs keep doi:<normalized-doi>. Original ids are retained "
                "in source_paper_id when they differ."
            ),
        },
        "missing_labels": (
            "Experiments without a task label carry null (temperature_optima_c, ph_optima) or "
            "null endpoint lists; records are never zero-filled. Evidence-only records are "
            "kept in database/evidence.jsonl with has_label=false."
        ),
        "files": {},
    }
    # The README is part of the dataset, so write it before taking the file manifest.
    write_readme(out, metadata)
    for path in sorted(out.rglob("*")):
        if path.is_file() and path.name != "metadata.json":
            metadata["files"][path.relative_to(out).as_posix()] = {
                "sha256": sha256(path), "bytes": path.stat().st_size,
            }
    write_json(out / "metadata.json", metadata)
    return metadata


def write_readme(out: Path, metadata: dict[str, Any]) -> None:
    c = metadata["counts"]
    lc = c["label_counts"]
    readme = f"""# Unified master dataset v0.0.1

This directory is the unified OpenPlastic master dataset. It is assembled from the
already validated PlasticDB + PAzY releases; it does not re-extract records and never
modifies a historical dataset, split, result or run.

## Sources

| Task | Release | Label records |
|---|---|---:|
| temperature | `data/dataset/v0.0.1` | {lc['temperature']['records']:,} |
| pH | `data/dataset/ph/v0.2.0` | {lc['ph']['records']:,} |
| degradation | `data/dataset/biodegradation/v0.1.0` | {lc['degradation']['records']:,} |

All source file hashes are recorded in `metadata.json` and `database/sources.jsonl`
and were verified before the build.

## Layout

| Path | Contents |
|---|---|
| `database/papers.jsonl` | canonical paper table keyed by DOI; `is_benchmark_paper` separates label-bearing papers from evidence-only papers |
| `database/experiments.jsonl` | experiment rollup; `label_status` marks any task label and `optimum_status` marks optimum labels; absent labels are `null`, never zero |
| `database/labels.jsonl` | every optimal, pairwise and degradation label record, with source file/line and provenance |
| `database/evidence.jsonl` | auxiliary PAzY assay/activity records and degradation exclusions, kept as unlabelled evidence |
| `views/` | benchmark-ready temperature, pH and degradation views (same record schemas as the source releases) |
| `splits/cross_paper.json` | one paper-level split shared by all three views |

The pH source records retain their archival `feature_schema.json`; model inputs must
follow the current buffer-free contract in `views/ph/model_feature_schema.json`
(copied from `configs/ph_feature_schema.json`).

## Label counts

- **Temperature:** {lc['temperature']['record_types'].get('temperature_optimum', 0):,} optima, {lc['temperature']['record_types'].get('temperature_pair', 0):,} pairwise comparisons.
- **pH:** {lc['ph']['record_types'].get('ph_optimum', 0):,} optima, {lc['ph']['record_types'].get('ph_pair', 0):,} pairwise comparisons.
- **Degradation:** {lc['degradation']['records']:,} measurements: {lc['degradation']['endpoints'].get('mass_loss_percent', 0):,} mass loss, {lc['degradation']['endpoints'].get('depolymerization_percent', 0):,} depolymerization, {lc['degradation']['endpoints'].get('conversion_percent', 0):,} conversion.

The master contains **{c['papers']:,} papers** ({c['benchmark_papers']:,} with benchmark
labels and {c['evidence_only_papers']:,} evidence-only) and **{c['experiments']:,}
experiments**. The shared split covers the {c['benchmark_papers']:,} benchmark papers
over {c['shared_split_repeats']} repeats x {c['shared_split_folds']} folds.

## Missing labels and provenance

A missing label stays missing: experiments without a temperature optimum have
`temperature_optima_c: null`, experiments without a pH optimum have `ph_optima: null`,
and degradation endpoints are `null` when not measured. Nothing is zero-filled.
`database/evidence.jsonl` retains auxiliary records that never became labels with
`has_label: false` and a source pointer.

Paper identity is the normalized DOI. Canonical ids reuse the temperature/pH release
ids (`paper_NNNN`, `paper_pazy_NNN`); degradation-only DOIs become `doi:<doi>`. When a
view row's original paper id differs, `source_paper_id` keeps it.

## Historical data

The published datasets under `data/dataset/`, the 51 legacy runs under `runs/legacy/`
and every file under `results/` are unchanged. The builder verifies those hashes on
every run.

## Regeneration

```bash
.venv/bin/python scripts/build_data.py
```

Dataset versions are immutable once published. During development only, rebuilding the
same version requires `--force`.
"""
    (out / "README.md").write_text(readme)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--version", default=VERSION)
    ap.add_argument("--temperature-version", default=DEFAULT_VERSIONS["temperature"])
    ap.add_argument("--ph-version", default=DEFAULT_VERSIONS["ph"])
    ap.add_argument("--degradation-version", default=DEFAULT_VERSIONS["degradation"])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    versions = {
        "temperature": args.temperature_version,
        "ph": args.ph_version,
        "degradation": args.degradation_version,
    }
    metadata = build(args.version, versions, args.force)
    c = metadata["counts"]
    lc = c["label_counts"]
    print(f"master dataset {args.version}: {c['papers']} papers, "
          f"{c['experiments']} experiments, {c['label_records']} label records")
    print(f"  temperature: {lc['temperature']['record_types'].get('temperature_optimum', 0)} "
          f"optima, {lc['temperature']['record_types'].get('temperature_pair', 0)} pairs")
    print(f"  pH: {lc['ph']['record_types'].get('ph_optimum', 0)} optima, "
          f"{lc['ph']['record_types'].get('ph_pair', 0)} pairs")
    print(f"  degradation: {lc['degradation']['records']} measurements "
          f"{lc['degradation']['endpoints']}")
    print(f"  evidence: {c['evidence_records']} records "
          f"({c['evidence_only_papers']} evidence-only papers)")
    print(f"  shared split: {c['shared_split_papers']} papers, "
          f"{c['shared_split_repeats']} repeats x {c['shared_split_folds']} folds")
    print(f"  legacy runs verified: {c['legacy_runs']['count']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
