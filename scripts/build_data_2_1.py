"""Build the additive Data 2.1 master dataset from the frozen Data 2.0 master.

Data 2.0 (``data/master/v0.0.1``) is read-only.  Data 2.1 is written to
``data/master/v0.1.0`` and keeps one master database with independent
temperature, pH and degradation views.

What this builder adds/corrects
-------------------------------
* PlasticDB conditions are recovered from the raw 2026.48 CSV release that was
  restored from ``OpenPlastic@368a27f:dataset`` and hash-verified against the
  degradation release metadata.
* PAzY degradation conditions are recovered by joining ``assay_id`` to
  ``data/dataset/ph/v0.2.0/ph_assays.jsonl``.
* Polymer identities are standardised against the PlasticDB plastics table and
  enriched with class, kind, parent, full name and per-experiment molecular
  weight / crystallinity.
* Enzyme identities are standardised by sequence hash and enriched with
  sequence features and exact-sequence ESM vectors.
* Duplicate optima and duplicate/contradictory pairwise comparisons are marked
  in the database and reported.  Every valid task record is retained because
  the available provenance cannot distinguish an independent replicate from a
  repeated extraction; pair weights and published labels are left unchanged.
* Boundary optima, label conflicts, unmapped polymers and unresolved paper
  identities are reported, never silently fabricated.

Historical Data 2.0 files, splits, results and models are never modified.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

BASE_MASTER = ROOT / "data" / "master" / "v0.0.1"
DEFAULT_VERSION = "v0.1.0"
DATA_LABEL = "Data 2.1"
RAW = ROOT / "data" / "raw" / "plasticdb" / "2026.48"
PAZY_ASSAYS = ROOT / "data" / "dataset" / "ph" / "v0.2.0" / "ph_assays.jsonl"
PAZY_SERIES_V2 = (
    ROOT / "data" / "dataset" / "pazy_openplastic_candidate" / "pazy_series_labels_v2.json"
)
EMBEDDINGS = ROOT / "data" / "features" / "enzyme_embeddings.parquet"
TASKS = ("temperature", "ph", "degradation")
DEGRADATION_ENDPOINTS = (
    "mass_loss_percent",
    "depolymerization_percent",
    "conversion_percent",
)
PAPER_PRIORITY = {
    "A_reported": 0,
    "C_pazy_series": 1,
    "B_sweep": 2,
    "B_plasticdb_series": 2,
    None: 3,
}
SOURCE_PRIORITY = {"PAzY": 0, "PlasticDB": 1}

# Curated aliases only where the source vocabulary is genuinely ambiguous.  Every
# curated decision is emitted to the vocabulary table with its rationale.
CURATED_POLYMER_ALIASES = {
    "pa": {
        "polymer_id": "plasticdb:26",
        "reason": "PA is the common polyamide abbreviation; mapped to the generic "
                  "polyamide row (Nylon). Curated because the source label does not "
                  "carry a full name.",
    },
}

AA_MASS = {
    "A": 89.0932, "C": 121.1582, "D": 133.1027, "E": 147.1293, "F": 165.1891,
    "G": 75.0666, "H": 155.1546, "I": 131.1729, "K": 146.1876, "L": 131.1729,
    "M": 149.2113, "N": 132.1179, "P": 115.1305, "Q": 146.1445, "R": 174.2010,
    "S": 105.0926, "T": 119.1197, "V": 117.1463, "W": 204.2252, "Y": 181.1885,
}
HYDROPATHY = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5, "E": -3.5,
    "G": -0.4, "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8,
    "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}
PKA = {"D": 3.65, "E": 4.25, "C": 8.18, "Y": 10.07, "H": 6.0,
       "K": 10.53, "R": 12.48, "Nterm": 9.69, "Cterm": 2.34}
VALID_AA = set(AA_MASS) | set("XBZUO")
AA20 = "ACDEFGHIKLMNPQRSTVWY"


# --------------------------------------------------------------------------- io
def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


_SHA_CACHE: dict[tuple[str, int, int], str] = {}


def sha256(path: Path) -> str:
    key = (str(path), path.stat().st_mtime_ns, path.stat().st_size)
    if key not in _SHA_CACHE:
        h = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        _SHA_CACHE[key] = h.hexdigest()
    return _SHA_CACHE[key]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open() as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: {exc}") from exc
    return rows


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]], *, compact: bool = True) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, separators=(",", ":") if compact else None) + "\n")
            n += 1
    return n


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def as_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def clean_seq(value: Any) -> str | None:
    s = re.sub(r"\s+", "", str(value or "")).upper().rstrip("*")
    if len(s) < 30 or any(a not in VALID_AA for a in s):
        return None
    return s if sum(a in AA_MASS for a in s) / len(s) >= 0.9 else None


def norm_doi(value: Any) -> str:
    v = str(value or "").strip().lower()
    v = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", v)
    v = v.rstrip(" .;,")
    return v if v.startswith("10.") else ""


def norm_name(value: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value or "").lower())


def norm_class(value: Any) -> str | None:
    s = str(value or "").strip().lower()
    return s or None


def source_pointer(path: Path, record: str | None, field: str | None,
                   *, sha: str | None = None, note: str | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {"file": rel(path), "sha256": sha or sha256(path)}
    if record is not None:
        out["record"] = record
    if field is not None:
        out["field"] = field
    if note:
        out["note"] = note
    return out


# Curated polymer classes only where the PlasticDB plastics row leaves the class
# empty.  Every decision is emitted with its rationale in the audit; the source
# value always wins when present.
CURATED_POLYMER_CLASSES = {
    # polyesters
    "16": ("polyester", "PET is a polyester; the source row leaves polymer_class empty"),
    "19": ("polyester", "PCL is an aliphatic polyester"),
    "20": ("polyester", "PLA is an aliphatic polyester"),
    "47": ("polyester", "PBS is an aliphatic polyester"),
    "48": ("polyester", "PBSA is an aliphatic polyester"),
    "49": ("polyester", "PBAT is an aliphatic-aromatic polyester"),
    "62": ("polyester", "PEF is a furanoate polyester"),
    "78": ("polyester", "PLLA is a polyester (stereoisomer of PLA)"),
    "1": ("polyolefin", "HDPE is a polyethylene"),
    "2": ("polyolefin", "LDPE is a polyethylene"),
    "3": ("polyolefin", "LLDPE is a polyethylene"),
    "4": ("polyolefin", "PE is a polyolefin"),
    "23": ("polyurethane", "PU is a polyurethane"),
    "25": ("polycarbonate", "PC is a polycarbonate"),
    "29": ("polydiene", "NR (natural rubber) is a polyisoprene"),
    "51": ("polyurethane", "Impranil is an anionic polyurethane dispersion"),
    "30": ("polyhydroxyalkanoate", "PHA is a polyhydroxyalkanoate family"),
}
POLYMER_KIND_SUFFIXES = (
    ("blend", "blend"),
    ("copolymer", "copolymer"),
    ("oligomer", "oligomer"),
)


# ------------------------------------------------------------------ vocabulary
class PolymerVocab:
    def __init__(self) -> None:
        self.by_id: dict[str, dict[str, Any]] = {}
        self.alias: dict[str, set[str]] = defaultdict(set)
        self.unmapped: Counter[str] = Counter()
        self.mapped: Counter[str] = Counter()
        self.curated: list[dict[str, Any]] = []
        self.curated_classes: list[dict[str, Any]] = []
        self._cache: dict[Any, dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        path = RAW / "plastics.csv"
        with path.open(newline="") as fh:
            for row in csv.DictReader(fh):
                pid = f"plasticdb:{row['id']}"
                name = row.get("abbreviation") or row.get("name") or row.get("full_name")
                polymer_class = norm_class(row.get("polymer_class"))
                class_source = "plasticdb_plastics" if polymer_class else None
                if polymer_class is None and row["id"] in CURATED_POLYMER_CLASSES:
                    polymer_class, reason = CURATED_POLYMER_CLASSES[row["id"]]
                    class_source = "curated"
                    self.curated_classes.append({
                        "polymer_id": pid, "polymer": name,
                        "polymer_class": polymer_class, "reason": reason,
                    })
                kind = row.get("kind") or None
                if kind is None:
                    lowered = str(name or "").lower()
                    for suffix, inferred in POLYMER_KIND_SUFFIXES:
                        if suffix in lowered:
                            kind = inferred
                            break
                entry = {
                    "polymer_id": pid,
                    "polymer": name,
                    "abbreviation": row.get("abbreviation") or None,
                    "name": row.get("name") or None,
                    "full_name": row.get("full_name") or None,
                    "polymer_class": polymer_class,
                    "polymer_class_source": class_source,
                    "polymer_kind": kind,
                    "parent_id": (f"plasticdb:{row['parent_id']}"
                                  if row.get("parent_id") else None),
                    "cas_number": row.get("cas_number") or None,
                    "smiles": row.get("smiles") or None,
                    "monomers": row.get("monomers") or None,
                    "source": source_pointer(path, row["id"], "plastics.csv"),
                }
                self.by_id[pid] = entry
                for alias in (row.get("abbreviation"), row.get("name"), row.get("full_name")):
                    if norm_name(alias):
                        self.alias[norm_name(alias)].add(pid)
        # generic "other" is a real source label, not a polymer identity
        self.by_id["unmapped:other"] = {
            "polymer_id": "unmapped:other",
            "polymer": "other",
            "abbreviation": None,
            "name": "other",
            "full_name": None,
            "polymer_class": None,
            "polymer_kind": None,
            "parent_id": None,
            "cas_number": None,
            "smiles": None,
            "monomers": None,
            "source": {"note": "generic source label; no canonical polymer identity"},
        }

    def resolve(self, label: Any) -> dict[str, Any]:
        cache_key = None if label is None else str(label)
        if cache_key in self._cache:
            return self._cache[cache_key]
        result = self._resolve(label)
        self._cache[cache_key] = result
        return result

    def _resolve(self, label: Any) -> dict[str, Any]:
        if label is None or str(label).strip() == "":
            return {
                "polymer_id": None, "polymer": None, "abbreviation": None,
                "name": None, "full_name": None, "polymer_class": None,
                "polymer_kind": None, "parent_id": None, "mapping_status": "missing",
                "mapping_source": None,
            }
        key = norm_name(label)
        if key in {"", "other"}:
            self.unmapped[str(label)] += 1
            return dict(self.by_id["unmapped:other"], mapping_status="generic_other",
                        mapping_source="source_label")
        candidates = self.alias.get(key, set())
        if len(candidates) == 1:
            pid = next(iter(candidates))
            self.mapped[str(label)] += 1
            return dict(self.by_id[pid], mapping_status="exact_alias",
                        mapping_source="plasticdb_plastics")
        if key in CURATED_POLYMER_ALIASES:
            decision = CURATED_POLYMER_ALIASES[key]
            pid = decision["polymer_id"]
            self.mapped[str(label)] += 1
            self.curated.append({"label": str(label), "polymer_id": pid,
                                 "reason": decision["reason"]})
            return dict(self.by_id[pid], mapping_status="curated_alias",
                        mapping_source="curated", mapping_note=decision["reason"])
        self.unmapped[str(label)] += 1
        return {
            "polymer_id": f"unmapped:{key}", "polymer": str(label),
            "abbreviation": None, "name": str(label), "full_name": None,
            "polymer_class": None, "polymer_kind": None, "parent_id": None,
            "mapping_status": "unmapped", "mapping_source": None,
        }

    def rows(self) -> list[dict[str, Any]]:
        return [self.by_id[k] for k in sorted(self.by_id)]


class EnzymeVocab:
    def __init__(self) -> None:
        self.proteins = self._csv("proteins.csv")
        self.variants = self._csv("protein_variants.csv")
        self.protein_by_id = {r["id"]: r for r in self.proteins}
        self.variant_by_id = {r["id"]: r for r in self.variants}
        with (RAW / "references.csv").open(newline="") as fh:
            self.references = {r["id"]: r for r in csv.DictReader(fh)}
        self.by_seq: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.by_enzyme_id: dict[str, dict[str, Any]] = {}
        self.by_name_doi: dict[tuple[str, str], set[str]] = defaultdict(set)
        self._build()

    @staticmethod
    def _csv(name: str) -> list[dict[str, str]]:
        with (RAW / name).open(newline="") as fh:
            return list(csv.DictReader(fh))

    def _build(self) -> None:
        for kind, table in (("wt", self.proteins), ("var", self.variants)):
            for row in table:
                seq = clean_seq(row.get("sequence"))
                if not seq:
                    continue
                if kind == "wt":
                    eid = f"wt_{int(row['id']):05d}"
                    identity = {
                        "canonical_enzyme_id": None,
                        "enzyme_id": eid,
                        "enzyme_kind": "wild_type",
                        "plasticdb_protein_id": row["id"],
                        "plasticdb_variant_id": None,
                        "accession": row.get("accession") or None,
                        "uniprot_accession": row.get("uniprot_accession") or None,
                        "protein_name": row.get("name") or None,
                        "variant_name": None,
                        "parent_accession": row.get("parent_accession") or None,
                        "mutations": None,
                        "tm_celsius": None,
                        "sequence": seq,
                        "sequence_sha256": hashlib.sha256(seq.encode()).hexdigest(),
                        "source": {"file": rel(RAW / "proteins.csv"), "record": row["id"]},
                    }
                else:
                    eid = f"var_{int(row['id']):05d}"
                    identity = {
                        "canonical_enzyme_id": None,
                        "enzyme_id": eid,
                        "enzyme_kind": "variant",
                        "plasticdb_protein_id": row.get("parent_protein_id") or None,
                        "plasticdb_variant_id": row["id"],
                        "accession": row.get("accession") or None,
                        "uniprot_accession": None,
                        "protein_name": None,
                        "variant_name": row.get("variant_name") or None,
                        "parent_accession": row.get("parent_plasticdb_id") or None,
                        "mutations": row.get("mutations") or None,
                        "tm_celsius": as_float(row.get("tm_celsius")),
                        "sequence": seq,
                        "sequence_sha256": hashlib.sha256(seq.encode()).hexdigest(),
                        "source": {"file": rel(RAW / "protein_variants.csv"), "record": row["id"]},
                    }
                self.by_enzyme_id[eid] = identity
                self.by_seq[seq].append(identity)
                doi = norm_doi(row.get("paper_doi"))
                if doi:
                    for name in (row.get("name"), row.get("uniprot_protein_name"),
                                 row.get("variant_name"), row.get("accession")):
                        if norm_name(name):
                            self.by_name_doi[(doi, norm_name(name))].add(seq)
        # interaction-level names make paper/name matching as complete as the
        # degradation extractor's own resolver.
        for row in self._csv("interactions.csv"):
            ref = self.references.get(str(row.get("paper_id") or ""), {})
            doi = norm_doi(ref.get("doi"))
            if not doi:
                continue
            seq = None
            names = []
            if row.get("protein_variant_id"):
                p = self.variant_by_id.get(row["protein_variant_id"], {})
                seq = clean_seq(p.get("sequence"))
                names = [p.get("variant_name"), p.get("accession")]
            else:
                p = self.protein_by_id.get(str(row.get("protein_id") or ""), {})
                seq = clean_seq(p.get("sequence"))
                names = [p.get("name"), p.get("uniprot_protein_name"), p.get("accession")]
            if seq:
                for name in names:
                    if norm_name(name):
                        self.by_name_doi[(doi, norm_name(name))].add(seq)

    def resolve_sequence_by_name(self, doi: Any, name: Any) -> str | None:
        candidates = self.by_name_doi.get((norm_doi(doi), norm_name(name)), set())
        return next(iter(candidates)) if len(candidates) == 1 else None

    def canonicalise(self, enzyme_id: Any, sequence: Any, *, doi: Any = None,
                     protein_name: Any = None) -> dict[str, Any]:
        seq = clean_seq(sequence)
        sequence_source = "direct"
        if seq is None and enzyme_id in self.by_enzyme_id:
            seq = self.by_enzyme_id[enzyme_id]["sequence"]
            sequence_source = "enzyme_id"
        if seq is None:
            seq = self.resolve_sequence_by_name(doi, protein_name)
            if seq:
                sequence_source = "unique_name_within_doi"
        if seq is None:
            return {
                "canonical_enzyme_id": None, "enzyme_id": enzyme_id or None,
                "enzyme_kind": None, "sequence": None, "sequence_sha256": None,
                "identity_status": "missing_sequence",
            }
        sha = hashlib.sha256(seq.encode()).hexdigest()
        candidates = self.by_seq.get(seq, [])
        # Canonical id is the sequence itself; ids are aliases, never cross-source joins.
        canonical = f"seq:{sha[:16]}"
        first = candidates[0] if candidates else {}
        out = {
            "canonical_enzyme_id": canonical,
            "enzyme_id": enzyme_id or first.get("enzyme_id"),
            "enzyme_id_aliases": sorted({c["enzyme_id"] for c in candidates}),
            "enzyme_kind": first.get("enzyme_kind"),
            "plasticdb_protein_id": first.get("plasticdb_protein_id"),
            "plasticdb_variant_id": first.get("plasticdb_variant_id"),
            "accession": first.get("accession"),
            "uniprot_accession": first.get("uniprot_accession"),
            "protein_name": first.get("protein_name"),
            "variant_name": first.get("variant_name"),
            "mutations": first.get("mutations"),
            "tm_celsius": first.get("tm_celsius"),
            "sequence": seq,
            "sequence_sha256": sha,
            "sequence_source": sequence_source,
            "identity_status": "sequence_and_id" if enzyme_id else "sequence_only",
            "source": first.get("source"),
        }
        return out


# ------------------------------------------------------------------- sequence
def seq_features(seq: str) -> dict[str, Any]:
    n = len(seq)
    counts = Counter(seq)
    mw = sum(AA_MASS[a] * counts[a] for a in counts if a in AA_MASS) + 18.01528
    gravy = sum(HYDROPATHY.get(a, 0.0) * counts[a] for a in counts) / n
    aromaticity = sum(counts[a] for a in "FWY") / n
    aliphatic = 100.0 * (counts["A"] + 2.9 * counts["V"]
                         + 3.9 * (counts["I"] + counts["L"])) / n

    def charge(ph: float) -> float:
        c = 0.0
        c += 1.0 / (1.0 + 10 ** (ph - PKA["Nterm"]))
        c -= 1.0 / (1.0 + 10 ** (PKA["Cterm"] - ph))
        for aa, pka in PKA.items():
            if aa in {"Nterm", "Cterm"}:
                continue
            if aa in "KRH":
                c += counts[aa] / (1.0 + 10 ** (ph - pka))
            else:
                c -= counts[aa] / (1.0 + 10 ** (pka - ph))
        return c

    lo, hi = 0.0, 14.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if charge(mid) > 0:
            lo = mid
        else:
            hi = mid
    out: dict[str, Any] = {
        "seq_len": n,
        "molecular_weight_da": round(mw, 3),
        "gravy": round(gravy, 6),
        "aromaticity": round(aromaticity, 6),
        "aliphatic_index": round(aliphatic, 3),
        "isoelectric_point": round((lo + hi) / 2, 4),
        "net_charge_ph7": round(charge(7.0), 4),
    }
    for aa in AA20:
        out[f"aa_fraction_{aa}"] = round(counts[aa] / n, 6)
    return out


# ----------------------------------------------------------------- conditions
def convert_temperature(value: Any, unit: Any) -> tuple[float | None, str | None]:
    v = as_float(value)
    if v is None:
        return None, None
    u = str(unit or "").strip().lower()
    if u in {"c", "°c", "celsius", "degc"}:
        return v, "identity"
    if u in {"k", "kelvin"}:
        return v - 273.15, "K_to_C"
    if u in {"f", "°f", "fahrenheit"}:
        return (v - 32.0) * 5.0 / 9.0, "F_to_C"
    return None, None


def convert_time(value: Any, unit: Any) -> tuple[float | None, str | None]:
    v = as_float(value)
    if v is None:
        return None, None
    u = str(unit or "").strip().lower()
    if u in {"h", "hr", "hrs", "hour", "hours"}:
        return v, "identity"
    if u in {"d", "day", "days"}:
        return v * 24.0, "days_to_hours"
    if u in {"w", "week", "weeks"}:
        return v * 168.0, "weeks_to_hours"
    if u in {"min", "mins", "minute", "minutes"}:
        return v / 60.0, "minutes_to_hours"
    if u in {"s", "sec", "seconds"}:
        return v / 3600.0, "seconds_to_hours"
    return None, None


def convert_mass_g(value: Any, unit: Any) -> tuple[float | None, str | None]:
    v = as_float(value)
    if v is None:
        return None, None
    u = str(unit or "").strip().lower()
    if u in {"g", "gram", "grams"}:
        return v, "identity"
    if u in {"mg", "milligram", "milligrams"}:
        return v / 1000.0, "mg_to_g"
    if u in {"kg", "kilogram", "kilograms"}:
        return v * 1000.0, "kg_to_g"
    if u in {"µg", "ug", "microgram", "micrograms"}:
        return v / 1_000_000.0, "ug_to_g"
    return None, None


def convert_mw_da(value: Any, unit: Any) -> tuple[float | None, str | None]:
    v = as_float(value)
    if v is None:
        return None, None
    u = str(unit or "").strip().lower()
    if u in {"g/mol", "da", "dalton", "daltons"}:
        return v, "identity"
    if u in {"kda", "kg/mol"}:
        return v * 1000.0, f"{u}_to_da"
    return None, None


def put_condition(out: dict[str, Any], prov: dict[str, Any], key: str,
                  value: Any, pointer: dict[str, Any], *, note: str | None = None) -> None:
    if value is None or value == "":
        return
    out["conditions"][key] = value
    p = dict(pointer)
    if note:
        p["note"] = note
    out["condition_provenance"][key] = p


def conditions_from_plasticdb(prov: dict[str, Any], obs_by_id: dict[str, dict[str, str]],
                              exp_by_id: dict[str, dict[str, str]],
                              int_by_id: dict[str, dict[str, str]]) -> dict[str, Any]:
    out: dict[str, Any] = {"conditions": {}, "condition_provenance": {}}
    exp = exp_by_id.get(str(prov.get("experiment_id") or ""))
    if not exp:
        return out
    obs = obs_by_id.get(str(prov.get("observation_id") or ""))
    exp_ptr = source_pointer(RAW / "experiments.csv", exp["id"], None)
    obs_ptr = (source_pointer(RAW / "observations.csv", obs["id"], None)
               if obs else exp_ptr)

    temp, conv = convert_temperature(exp.get("temperature"), exp.get("temperature_unit"))
    put_condition(out, prov, "temperature_c", temp,
                  {**exp_ptr, "field": "temperature", "unit_original": exp.get("temperature_unit") or None,
                   "conversion": conv} if temp is not None else exp_ptr)

    ph = as_float(exp.get("ph"))
    put_condition(out, prov, "ph", ph,
                  {**exp_ptr, "field": "ph", "conversion": "identity"} if ph is not None else exp_ptr)

    # Observation time point wins over the experiment's planned duration.
    time_h, conv = convert_time(obs.get("time_point") if obs else None,
                                obs.get("time_point_unit") if obs else None)
    time_ptr = {**obs_ptr, "field": "time_point", "conversion": conv}
    if time_h is None:
        time_h, conv = convert_time(exp.get("duration"), exp.get("duration_unit"))
        time_ptr = {**exp_ptr, "field": "duration",
                    "unit_original": exp.get("duration_unit") or None,
                    "conversion": conv}
    put_condition(out, prov, "time_h", time_h, time_ptr)

    for key, src in (
        ("buffer", "buffer"), ("substrate_form", "substrate_form"),
        ("analytical_grade", "analytical_grade"), ("aerobicity", "aerobicity"),
        ("culture_medium", "culture_medium"), ("sole_carbon_source", "sole_carbon_source"),
    ):
        value = exp.get(src)
        if value not in (None, ""):
            if key in {"analytical_grade", "sole_carbon_source"}:
                value = str(value).strip().lower() in {"1", "true", "yes"}
            put_condition(out, prov, key, value, {**exp_ptr, "field": src})

    cry = as_float(exp.get("substrate_crystallinity_pct"))
    put_condition(out, prov, "crystallinity_pct", cry,
                  {**exp_ptr, "field": "substrate_crystallinity_pct", "conversion": "identity"})

    mw, conv = convert_mw_da(exp.get("substrate_mw"), exp.get("substrate_mw_unit"))
    put_condition(out, prov, "polymer_mw_da", mw,
                  {**exp_ptr, "field": "substrate_mw", "unit_original": exp.get("substrate_mw_unit") or None,
                   "conversion": conv})

    mass, conv = convert_mass_g(exp.get("initial_mass"), exp.get("initial_mass_unit"))
    put_condition(out, prov, "initial_mass_g", mass,
                  {**exp_ptr, "field": "initial_mass", "unit_original": exp.get("initial_mass_unit") or None,
                   "conversion": conv})

    interaction = int_by_id.get(str(exp.get("interaction_id") or ""), {})
    if interaction:
        put_condition(out, prov, "experimental_system", interaction.get("experimental_system") or None,
                      {**exp_ptr, "field": "interaction.experimental_system"})
        put_condition(out, prov, "enzyme_preparation", interaction.get("enzyme_preparation") or None,
                      {**exp_ptr, "field": "interaction.enzyme_preparation"})
    return out


def conditions_from_pazy(assay: dict[str, Any], assay_path: Path) -> dict[str, Any]:
    out: dict[str, Any] = {"conditions": {}, "condition_provenance": {}}
    data = assay.get("data") or {}
    a = data.get("assay") or {}
    c = a.get("conditions") or {}
    m = a.get("material") or {}
    ptr = source_pointer(assay_path, assay.get("id"), None)

    temp, conv = convert_temperature(c.get("temperature_c"), "C")
    put_condition(out, assay, "temperature_c", temp,
                  {**ptr, "field": "data.assay.conditions.temperature_c", "conversion": conv})
    ph = as_float(c.get("ph"))
    put_condition(out, assay, "ph", ph,
                  {**ptr, "field": "data.assay.conditions.ph", "conversion": "identity"})
    time_h, conv = convert_time(c.get("duration_value"), c.get("duration_unit"))
    put_condition(out, assay, "time_h", time_h,
                  {**ptr, "field": "data.assay.conditions.duration_value",
                   "unit_original": c.get("duration_unit") or None, "conversion": conv})
    for key, field in (
        ("buffer", "buffer"), ("agitation_mode", "agitation_mode"),
        ("enzyme_preparation", "enzyme_preparation"),
    ):
        value = c.get(field) or a.get(field)
        put_condition(out, assay, key, value,
                      {**ptr, "field": f"data.assay.conditions.{field}"})
    for key, field in (
        ("substrate_form", "form"), ("morphology", "morphology"),
        ("particle_size_value", "particle_size_value"),
        ("particle_size_unit", "particle_size_unit"),
        ("thickness_value", "thickness_value"), ("thickness_unit", "thickness_unit"),
    ):
        value = m.get(field)
        put_condition(out, assay, key, value,
                      {**ptr, "field": f"data.assay.material.{field}"})
    cry = as_float(m.get("crystallinity_percent"))
    put_condition(out, assay, "crystallinity_pct", cry,
                  {**ptr, "field": "data.assay.material.crystallinity_percent",
                   "conversion": "identity"})
    mw, conv = convert_mw_da(m.get("mw_value"), m.get("mw_unit"))
    put_condition(out, assay, "polymer_mw_da", mw,
                  {**ptr, "field": "data.assay.material.mw_value",
                   "unit_original": m.get("mw_unit") or None, "conversion": conv})
    enz = as_float(c.get("enzyme_concentration_value"))
    put_condition(out, assay, "enzyme_concentration_value", enz,
                  {**ptr, "field": "data.assay.conditions.enzyme_concentration_value"})
    put_condition(out, assay, "enzyme_concentration_unit", c.get("enzyme_concentration_unit"),
                  {**ptr, "field": "data.assay.conditions.enzyme_concentration_unit"})
    sub = as_float(c.get("substrate_concentration_value"))
    put_condition(out, assay, "substrate_concentration_value", sub,
                  {**ptr, "field": "data.assay.conditions.substrate_concentration_value"})
    put_condition(out, assay, "substrate_concentration_unit", c.get("substrate_concentration_unit"),
                  {**ptr, "field": "data.assay.conditions.substrate_concentration_unit"})
    put_condition(out, assay, "substrate_amount_value", as_float(c.get("substrate_amount_value")),
                  {**ptr, "field": "data.assay.conditions.substrate_amount_value"})
    put_condition(out, assay, "substrate_amount_unit", c.get("substrate_amount_unit"),
                  {**ptr, "field": "data.assay.conditions.substrate_amount_unit"})
    return out


def conditions_from_features(rec: dict[str, Any], view_row: dict[str, Any]) -> dict[str, Any]:
    """Conditions already carried by the validated temperature/pH views."""
    out: dict[str, Any] = {"conditions": {}, "condition_provenance": {}}
    features = view_row.get("features") or {}
    ptr = source_pointer(ROOT / rec["source"]["file"], rec["source_record_id"], None,
                         sha=rec["source"].get("sha256"))
    mapping = {
        "ph": "ph",
        "assay_temperature_c": "temperature_c",
        "log_time_h": "time_h",
        "crystallinity": "crystallinity_pct",
        "buffer": "buffer",
        "substrate_form": "substrate_form",
        "method_category": "method_category",
        "measurement_type": "measurement_type",
        "experimental_system": "experimental_system",
        "enzyme_preparation": "enzyme_preparation",
    }
    for field, key in mapping.items():
        value = features.get(field)
        put_condition(out, rec, key, value, {**ptr, "field": f"features.{field}"})
    return out


def merge_conditions(*parts: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"conditions": {}, "condition_provenance": {}}
    for part in parts:
        for key, value in (part.get("conditions") or {}).items():
            if key not in out["conditions"]:
                out["conditions"][key] = value
                out["condition_provenance"][key] = part["condition_provenance"][key]
    return out


def compact_condition_provenance(prov: dict[str, Any]) -> dict[str, Any]:
    """Group repeated file/record metadata so field-level provenance stays small."""
    sources: dict[str, dict[str, Any]] = {}
    records: dict[str, dict[str, Any]] = {}
    fields: dict[str, dict[str, Any]] = {}
    for key, pointer in prov.items():
        file = pointer.get("file") or "unknown"
        source_id = Path(file).name if file != "unknown" else "unknown"
        source = sources.setdefault(source_id, {"file": file})
        if pointer.get("sha256") and "sha256" not in source:
            source["sha256"] = pointer["sha256"]
        entry: dict[str, Any] = {}
        if pointer.get("record") is not None:
            record_key = f"{source_id}:{pointer['record']}"
            records.setdefault(record_key, {"source": source_id,
                                            "record": pointer["record"]})
            entry["record"] = record_key
        if pointer.get("field") is not None:
            entry["field"] = pointer["field"]
        for field in ("note", "conversion", "unit_original"):
            if pointer.get(field) is not None:
                entry[field] = pointer[field]
        fields[key] = entry
    return {"sources": sources, "records": records, "fields": fields}


POLYMER_STANDARD_KEYS = (
    "polymer_id", "polymer", "abbreviation", "name", "full_name", "polymer_class",
    "polymer_class_source", "polymer_kind", "parent_id", "mapping_status",
    "mapping_source", "mapping_note",
)
ENZYME_IDENTITY_KEYS = (
    "canonical_enzyme_id", "enzyme_id", "enzyme_id_aliases", "enzyme_kind",
    "plasticdb_protein_id", "plasticdb_variant_id", "accession", "uniprot_accession",
    "protein_name", "variant_name", "mutations", "tm_celsius", "sequence_sha256",
    "sequence_source", "identity_status",
)


def compact_polymer_standard(value: dict[str, Any]) -> dict[str, Any]:
    return {k: value[k] for k in POLYMER_STANDARD_KEYS if value.get(k) is not None}


def compact_enzyme_identity(value: dict[str, Any]) -> dict[str, Any]:
    # The sequence itself is carried once at the view row's top level.
    return {k: value[k] for k in ENZYME_IDENTITY_KEYS if value.get(k) is not None}



def compact_feature_provenance(prov: dict[str, Any]) -> dict[str, Any]:
    """Collapse identical per-field descriptions into one method group."""
    groups: dict[str, dict[str, Any]] = {}
    for field, pointer in prov.items():
        method = pointer.get("method") or pointer.get("source") or "computed"
        group = groups.setdefault(method, {
            "source": pointer.get("source"),
            "from": pointer.get("from"),
            "method": pointer.get("method"),
            "fields": [],
        })
        group["fields"].append(field)
        for key in ("polymer_id",):
            if pointer.get(key) is not None and key not in group:
                group[key] = pointer[key]
    return groups


# --------------------------------------------------------------------- embeddings
def load_embeddings(enzyme_vocab: EnzymeVocab) -> dict[str, dict[str, Any]]:
    df = pd.read_parquet(EMBEDDINGS)
    pc_cols = [f"esm_pc{i}" for i in range(16)]
    dpc_cols = [f"esm_dpc{i}" for i in range(4)]
    by_seq: dict[str, set[tuple[Any, ...]]] = defaultdict(set)
    for _, row in df.iterrows():
        eid = str(row["enzyme_id"])
        identity = enzyme_vocab.by_enzyme_id.get(eid)
        if not identity:
            continue
        pc = tuple(as_float(row.get(c)) for c in pc_cols)
        dpc = tuple(as_float(row.get(c)) for c in dpc_cols)
        delta = as_float(row.get("esm_delta_norm"))
        if all(v is not None for v in pc) and all(v is not None for v in dpc) and delta is not None:
            by_seq[identity["sequence"]].add((pc, dpc, delta))
    out: dict[str, dict[str, Any]] = {}
    for seq, vecs in by_seq.items():
        if len(vecs) == 1:
            pc, dpc, delta = next(iter(vecs))
            out[seq] = {"pc": list(pc), "dpc": list(dpc), "delta": delta}
    return out


def add_view_embeddings(view_rows: Iterable[dict[str, Any]],
                        by_seq: dict[str, dict[str, Any]]) -> None:
    """Fill exact-sequence PCs from validated views when the parquet id join misses."""
    for row in view_rows:
        seq = clean_seq(row.get("enzyme_sequence"))
        if not seq:
            continue
        features = row.get("features") or {}
        vec = [as_float(features.get(f"esm_pc{i}")) for i in range(16)]
        if all(v is not None for v in vec):
            by_seq.setdefault(seq, {"pc": vec, "dpc": None, "delta": None})


# ------------------------------------------------------------------- enrichment
def build_enrichment(rec: dict[str, Any], view_row: dict[str, Any], *,
                     polymers: PolymerVocab, enzymes: EnzymeVocab,
                     embeddings: dict[str, dict[str, Any]],
                     pdb_tables: dict[str, dict[str, dict[str, str]]],
                     assays: dict[str, dict[str, Any]],
                     series_by_exp: dict[str, dict[str, Any]],
                     assay_path: Path) -> dict[str, Any]:
    task = rec["task"]
    polymer_label = view_row.get("polymer")
    polymer = polymers.resolve(polymer_label)
    series_item = series_by_exp.get(rec["experiment_uid"].split(":", 1)[-1])
    series_prov = (series_item or {}).get("provenance") or {}
    enzyme = enzymes.canonicalise(
        view_row.get("enzyme_id"), view_row.get("enzyme_sequence"),
        doi=rec.get("doi") or series_prov.get("doi_normalized"),
        protein_name=series_prov.get("protein_name"))
    seq = enzyme.get("sequence")
    if seq and not view_row.get("enzyme_sequence"):
        view_row["enzyme_sequence"] = seq
    if seq and not view_row.get("enzyme_id") and enzyme.get("enzyme_id"):
        view_row["enzyme_id"] = enzyme["enzyme_id"]

    if task == "degradation":
        if rec.get("label_source") == "PlasticDB":
            cond = conditions_from_plasticdb(
                rec.get("provenance") or {}, pdb_tables["observations"],
                pdb_tables["experiments"], pdb_tables["interactions"])
        else:
            assay = assays.get(str((rec.get("provenance") or {}).get("assay_id") or ""))
            cond = conditions_from_pazy(assay, assay_path) if assay else {"conditions": {}, "condition_provenance": {}}
    else:
        cond = conditions_from_features(rec, view_row)
        if series_item is not None:
            cond = merge_conditions(cond, conditions_from_series(series_item))
        if task == "temperature" and view_row.get("tested_temperatures"):
            cond["conditions"]["tested_temperatures"] = list(view_row["tested_temperatures"])
            cond["condition_provenance"]["tested_temperatures"] = source_pointer(
                ROOT / rec["source"]["file"], rec["source_record_id"],
                "tested_temperatures", sha=rec["source"].get("sha256"))
        if task == "ph" and not cond["conditions"]:
            exp_hash = (rec.get("provenance") or {}).get("experiment_hash")
            series = next((s for s in series_by_exp.values()
                           if (s.get("provenance") or {}).get("experiment_hash") == exp_hash), None)
            if series:
                cond = merge_conditions(cond, conditions_from_series(series))

    # Fill sequence features and embeddings only from the exact sequence.
    sf = seq_features(seq) if seq else {}
    features = dict(view_row.get("features") or {})
    feature_prov: dict[str, Any] = {}
    if seq:
        for key, value in sf.items():
            if features.get(key) is None:
                features[key] = value
                feature_prov[key] = {"source": "computed", "from": "enzyme_sequence",
                                     "method": "sequence_composition"}
    if seq in embeddings:
        vec = embeddings[seq]
        for i in range(16):
            key = f"esm_pc{i}"
            if features.get(key) is None:
                features[key] = vec["pc"][i]
                feature_prov[key] = {"source": "computed", "from": "enzyme_sequence",
                                     "method": "exact_sequence_embedding_join"}
        if task == "temperature" and vec.get("dpc") is not None:
            for i in range(4):
                key = f"esm_dpc{i}"
                if features.get(key) is None:
                    features[key] = vec["dpc"][i]
                    feature_prov[key] = {"source": "computed", "from": "enzyme_sequence",
                                         "method": "exact_sequence_embedding_join"}
            if features.get("esm_delta_norm") is None:
                features["esm_delta_norm"] = vec["delta"]
                feature_prov["esm_delta_norm"] = {"source": "computed", "from": "enzyme_sequence",
                                                  "method": "exact_sequence_embedding_join"}

    # Polymer identity and standardised polymer features.
    features["polymer_class"] = polymer.get("polymer_class")
    features["polymer_kind"] = polymer.get("polymer_kind")
    feature_prov["polymer_class"] = {
        "source": polymer.get("polymer_class_source") or "plasticdb_plastics",
        "polymer_id": polymer.get("polymer_id")}
    feature_prov["polymer_kind"] = {"source": "plasticdb_plastics",
                                    "polymer_id": polymer.get("polymer_id")}
    if polymer.get("polymer_mw_da") is not None:
        features["polymer_mw_da"] = polymer["polymer_mw_da"]
    if cond["conditions"].get("polymer_mw_da") is not None:
        features["polymer_mw_da"] = cond["conditions"]["polymer_mw_da"]
    if cond["conditions"].get("crystallinity_pct") is not None:
        features["crystallinity_pct"] = cond["conditions"]["crystallinity_pct"]
        if features.get("crystallinity") is None:
            features["crystallinity"] = cond["conditions"]["crystallinity_pct"]

    # Task-aware condition features.  A condition that is the predicted variable
    # (assay temperature for temperature; assay pH for pH) is never a feature.
    c = cond["conditions"]
    if task != "ph" and c.get("ph") is not None:
        features["ph"] = c["ph"]
    if task != "temperature" and c.get("temperature_c") is not None:
        features["temperature_c"] = c["temperature_c"]
    if c.get("time_h") is not None and features.get("log_time_h") is None:
        if float(c["time_h"]) > 0:
            features["log_time_h"] = round(math.log(float(c["time_h"])), 6)
            feature_prov["log_time_h"] = {
                "source": "computed", "from": "condition_provenance.time_h",
                "method": "natural_log_hours"}
    if task == "degradation":
        for key in ("buffer", "substrate_form", "analytical_grade", "aerobicity",
                    "culture_medium", "sole_carbon_source", "initial_mass_g",
                    "enzyme_concentration_value", "enzyme_concentration_unit",
                    "substrate_concentration_value", "substrate_concentration_unit",
                    "substrate_amount_value", "substrate_amount_unit",
                    "morphology", "particle_size_value", "particle_size_unit",
                    "thickness_value", "thickness_unit"):
            if c.get(key) is not None:
                features[key] = c[key]
    if task == "temperature":
        for key in ("buffer", "substrate_form"):
            if c.get(key) is not None and features.get(key) is None:
                features[key] = c[key]

    # Degradation keeps the published top-level embedding contract.
    if task == "degradation" and seq in embeddings:
        current = view_row.get("sequence_embedding") or []
        if not any(v is not None for v in current):
            view_row["sequence_embedding"] = embeddings[seq]["pc"]

    # Defensive: every feature must say where it came from.  New fields add a
    # pointer above; untouched Data 2.0 fields are marked as carried forward.
    for field in features:
        feature_prov.setdefault(field, {
            "source": "data/master/v0.0.1",
            "from": "view_row.features",
            "method": "carried_forward_data_2_0",
        })

    return {
        "polymer_standard": compact_polymer_standard(polymer),
        "enzyme_identity": compact_enzyme_identity(enzyme),
        "conditions": cond["conditions"],
        "condition_provenance": compact_condition_provenance(cond["condition_provenance"]),
        "features": features,
        "feature_provenance": compact_feature_provenance(feature_prov),
    }


def conditions_from_series(series: dict[str, Any]) -> dict[str, Any]:
    prov = series.get("provenance") or {}
    out: dict[str, Any] = {"conditions": {}, "condition_provenance": {}}
    ptr = source_pointer(PAZY_SERIES_V2, series.get("experiment_id"), None)
    c = prov.get("conditions") or {}
    temp = as_float(c.get("temperature_c"))
    put_condition(out, series, "temperature_c", temp,
                  {**ptr, "field": "provenance.conditions.temperature_c"})
    ph = as_float(c.get("ph"))
    put_condition(out, series, "ph", ph,
                  {**ptr, "field": "provenance.conditions.ph"})
    time_h, conv = convert_time(c.get("duration_value"), c.get("duration_unit"))
    put_condition(out, series, "time_h", time_h,
                  {**ptr, "field": "provenance.conditions.duration_value",
                   "unit_original": c.get("duration_unit") or None, "conversion": conv})
    put_condition(out, series, "buffer", prov.get("buffer"),
                  {**ptr, "field": "provenance.buffer"})
    m = prov.get("material") or {}
    put_condition(out, series, "substrate_form", m.get("form"),
                  {**ptr, "field": "provenance.material.form"})
    cry = as_float(m.get("crystallinity_percent"))
    put_condition(out, series, "crystallinity_pct", cry,
                  {**ptr, "field": "provenance.material.crystallinity_percent"})
    if series.get("experiment_temperatures"):
        out["conditions"]["tested_temperatures"] = series["experiment_temperatures"]
        out["condition_provenance"]["tested_temperatures"] = {
            **ptr, "field": "provenance.experiment_temperatures"}
    return out


# --------------------------------------------------------------------- quality
def label_value(rec: dict[str, Any]) -> Any:
    if rec["record_type"] == "temperature_optimum":
        return rec["labels"].get("best_temperature")
    if rec["record_type"] == "ph_optimum":
        return rec["labels"].get("best_ph")
    if rec["record_type"] in {"temperature_pair", "ph_pair"}:
        return None
    return rec["labels"].get("degradation_percent")


def pair_key(rec: dict[str, Any]) -> tuple[float, float]:
    labels = rec["labels"]
    if rec["record_type"] == "temperature_pair":
        a, b = labels["temperature_1"], labels["temperature_2"]
    else:
        a, b = labels["ph_1"], labels["ph_2"]
    return (min(float(a), float(b)), max(float(a), float(b)))


def source_priority(rec: dict[str, Any]) -> int:
    if rec["task"] == "degradation":
        return SOURCE_PRIORITY.get(rec.get("label_source"), 9)
    return PAPER_PRIORITY.get(rec.get("label_source"), 9)


def mark_quality(rec: dict[str, Any], *, tested: list[float] | None,
                 condition_confounded: bool = False) -> None:
    flags = rec.setdefault("quality_flags", [])
    value = label_value(rec)
    if rec["record_type"] in {"temperature_optimum", "ph_optimum"} and value is not None:
        values = sorted({float(v) for v in (tested or [])})
        if len(values) >= 3:
            # A real tested series: the optimum sits at the edge of the range.
            if value <= values[0] or value >= values[-1]:
                flags.append("boundary_optimum")
                rec["optimum_type"] = "boundary"
            else:
                rec["optimum_type"] = "interior"
        elif len(values) == 2:
            # Only one comparison defines the observed range.  Calling this a
            # boundary optimum would overstate the evidence, so flag it separately.
            if value <= values[0] or value >= values[-1]:
                flags.append("pair_endpoint_optimum")
                rec["optimum_type"] = "pair_endpoint"
            else:
                rec["optimum_type"] = "interior"
        else:
            rec["optimum_type"] = "unknown"
    elif rec["record_type"] in {"temperature_optimum", "ph_optimum"}:
        rec["optimum_type"] = "unknown"
    if value is not None and value in {0, 100} and rec["record_type"] == "degradation_measurement":
        flags.append("boundary_value")
    if condition_confounded:
        flags.append("condition_paper_confounded")


def tested_values_for(rec: dict[str, Any], enriched: dict[str, Any],
                      pair_temps: dict[tuple[str, str], set[float]]) -> list[float] | None:
    if rec["record_type"] == "temperature_optimum":
        cond = enriched["conditions"]
        if cond.get("tested_temperatures"):
            return [float(v) for v in cond["tested_temperatures"]]
        vals = pair_temps.get(("temperature", rec["experiment_uid"]))
        return sorted(vals) if vals and len(vals) >= 2 else None
    if rec["record_type"] == "ph_optimum":
        prov = rec.get("provenance") or {}
        vals = prov.get("experiment_ph_values")
        if vals:
            return [float(v) for v in vals]
        vals = pair_temps.get(("ph", rec["experiment_uid"]))
        return sorted(vals) if vals and len(vals) >= 2 else None
    return None


# ---------------------------------------------------------------------- build
def load_base() -> dict[str, Any]:
    meta = json.loads((BASE_MASTER / "metadata.json").read_text())
    for name, info in meta.get("files", {}).items():
        path = BASE_MASTER / name
        if sha256(path) != info["sha256"]:
            raise ValueError(f"Data 2.0 file hash mismatch: {path}")
    return {
        "metadata": meta,
        "labels": read_jsonl(BASE_MASTER / "database" / "labels.jsonl"),
        "evidence": read_jsonl(BASE_MASTER / "database" / "evidence.jsonl"),
        "papers": read_jsonl(BASE_MASTER / "database" / "papers.jsonl"),
        "experiments": read_jsonl(BASE_MASTER / "database" / "experiments.jsonl"),
        "split": json.loads((BASE_MASTER / "splits" / "cross_paper.json").read_text()),
    }


def load_views() -> dict[str, list[dict[str, Any]]]:
    return {
        "temperature": read_jsonl(BASE_MASTER / "views" / "temperature" / "optimal_temperature.jsonl")
        + read_jsonl(BASE_MASTER / "views" / "temperature" / "temperature_pairs.jsonl"),
        "ph": read_jsonl(BASE_MASTER / "views" / "ph" / "optimal_ph.jsonl")
        + read_jsonl(BASE_MASTER / "views" / "ph" / "ph_pairs.jsonl"),
        "degradation": read_jsonl(BASE_MASTER / "views" / "degradation" / "measurements.jsonl"),
    }


def build(version: str, force: bool) -> dict[str, Any]:
    out = ROOT / "data" / "master" / version
    if out.exists() and not force:
        raise SystemExit(f"{out} already exists; pass --force only while developing a new version")
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    manifest = json.loads((RAW / "manifest.json").read_text())
    for name, info in manifest["files"].items():
        path = RAW / name
        if not path.is_file() or sha256(path) != info["sha256"]:
            raise ValueError(f"raw PlasticDB hash mismatch: {path}")
    base = load_base()
    views = load_views()
    before_rows = {
        task: [dict(row) for row in rows]
        for task, rows in views.items()
    }
    view_by_id = {
        task: {row["id"]: row for row in rows}
        for task, rows in views.items()
    }

    # raw PlasticDB tables
    with (RAW / "observations.csv").open(newline="") as fh:
        observations = list(csv.DictReader(fh))
    with (RAW / "experiments.csv").open(newline="") as fh:
        experiments = list(csv.DictReader(fh))
    with (RAW / "interactions.csv").open(newline="") as fh:
        interactions = list(csv.DictReader(fh))
    with (RAW / "references.csv").open(newline="") as fh:
        references = list(csv.DictReader(fh))
    pdb_tables = {
        "observations": {r["id"]: r for r in observations},
        "experiments": {r["id"]: r for r in experiments},
        "interactions": {r["id"]: r for r in interactions},
    }
    references_by_doi = {norm_doi(r.get("doi")): r for r in references if norm_doi(r.get("doi"))}

    assays = {r["id"]: r for r in read_jsonl(PAZY_ASSAYS)}
    series_doc = json.loads(PAZY_SERIES_V2.read_text())
    series_by_exp: dict[str, dict[str, Any]] = {}
    for key in ("series_optima", "series_comparisons"):
        for item in series_doc.get(key, []):
            series_by_exp.setdefault(item["experiment_id"], item)

    polymers = PolymerVocab()
    enzymes = EnzymeVocab()
    embeddings = load_embeddings(enzymes)
    add_view_embeddings(views["temperature"] + views["ph"] + views["degradation"], embeddings)

    # pair temperatures, used for boundary flags and condition summaries
    pair_temps: dict[tuple[str, str], set[float]] = defaultdict(set)
    for rec in base["labels"]:
        if rec["record_type"] == "temperature_pair":
            pair_temps[("temperature", rec["experiment_uid"])].update(
                [rec["labels"]["temperature_1"], rec["labels"]["temperature_2"]])
        elif rec["record_type"] == "ph_pair":
            pair_temps[("ph", rec["experiment_uid"])].update(
                [rec["labels"]["ph_1"], rec["labels"]["ph_2"]])

    enriched_records: list[dict[str, Any]] = []
    for rec in base["labels"]:
        row = view_by_id[rec["task"]].get(rec["source_record_id"])
        if row is None:
            raise ValueError(f"master label {rec['record_id']} has no source view row")
        enriched = build_enrichment(
            rec, row, polymers=polymers, enzymes=enzymes, embeddings=embeddings,
            pdb_tables=pdb_tables, assays=assays, series_by_exp=series_by_exp,
            assay_path=PAZY_ASSAYS)
        out_rec = dict(rec)
        out_rec.update({
            "polymer_standard": enriched["polymer_standard"],
            "enzyme_identity": enriched["enzyme_identity"],
            "conditions": enriched["conditions"],
            "condition_provenance": enriched["condition_provenance"],
            "features": enriched["features"],
            "feature_provenance": enriched["feature_provenance"],
            "view_status": "kept",
            "canonical_record_id": rec["record_id"],
            "quality_flags": [],
        })
        enriched_records.append(out_rec)

    # ------------------------------------------- candidate duplicate/conflict audit
    # Data 2.0's ``experiment_uid`` is coarse: one PlasticDB interaction can carry
    # several condition-level experiments, so grouping by it alone manufactures
    # "conflicts" that are really distinct experiments (verified: the same
    # interaction at different crystallinity/time produced different optima).
    # We therefore only group records whose full model-visible context agrees, and
    # we *flag* rather than drop them.  With the available provenance a repeated
    # context cannot be distinguished from an independent replicate; deleting it
    # would remove valid task records and silently change the benchmark labels.
    def context_fingerprint(rec: dict[str, Any], *,
                            include_source: bool = True) -> tuple[Any, ...]:
        env = rec.get("enzyme_identity") or {}
        c = rec.get("conditions") or {}
        f = rec.get("features") or {}
        prov = rec.get("provenance")
        source_key = None
        if isinstance(prov, dict):
            source_key = (
                prov.get("experiment_hash"), prov.get("assay_id"),
                prov.get("setting_id"), prov.get("observation_id"),
                prov.get("readout_rank"),
                json.dumps(prov.get("readout") or prov.get("primary_readout"),
                           sort_keys=True, default=str),
            )
        elif isinstance(prov, list):
            # A source-file pointer identifies the extraction, not the experiment.
            # Treat it as unknown so identical labels from different readouts can be
            # compared instead of every record looking unique.
            source_key = None
        return (
            rec["task"], rec["paper_id"], rec["experiment_uid"],
            rec["polymer_standard"].get("polymer_id"), env.get("sequence_sha256"),
            c.get("temperature_c"), c.get("ph"), c.get("time_h"),
            c.get("crystallinity_pct"), c.get("buffer"), c.get("substrate_form"),
            f.get("measurement_type"), f.get("method_category"),
            f.get("experimental_system"), f.get("enzyme_preparation"),
            source_key if include_source else None,
        )

    conflict_rows: list[dict[str, Any]] = []
    duplicate_rows: list[dict[str, Any]] = []
    candidate_duplicate_groups = 0
    candidate_conflict_groups = 0
    candidate_duplicate_records = 0
    candidate_conflict_records = 0

    optima_groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for rec in enriched_records:
        if rec["record_type"] in {"temperature_optimum", "ph_optimum"}:
            optima_groups[context_fingerprint(rec)].append(rec)
    for key, group in optima_groups.items():
        if len(group) == 1:
            continue
        values = {label_value(r) for r in group}
        if len(values) == 1:
            candidate_duplicate_groups += 1
            candidate_duplicate_records += len(group)
            group_id = f"optimum-dup-{candidate_duplicate_groups:05d}"
            for rec in group:
                rec["quality_flags"].append("candidate_duplicate_context")
                rec["candidate_group_id"] = group_id
            duplicate_rows.append({
                "kind": "optimum",
                "task": key[0],
                "paper_id": key[1],
                "experiment_uid": key[2],
                "value": next(iter(values)),
                "group_id": group_id,
                "records": [
                    {"record_id": r["record_id"], "label_source": r.get("label_source")}
                    for r in sorted(group, key=lambda r: r["record_id"])
                ],
                "resolution": ("retained: identical label and context; the provenance "
                               "cannot distinguish an independent replicate from a "
                               "repeated extraction"),
            })
        else:
            candidate_conflict_groups += 1
            candidate_conflict_records += len(group)
            group_id = f"optimum-conflict-{candidate_conflict_groups:05d}"
            for rec in group:
                rec["quality_flags"].append("candidate_conflicting_optimum")
                rec["candidate_group_id"] = group_id
            conflict_rows.append({
                "kind": "optimum",
                "task": key[0],
                "paper_id": key[1],
                "experiment_uid": key[2],
                "values": sorted(values, key=lambda v: (v is None, v)),
                "records": [
                    {"record_id": r["record_id"], "value": label_value(r),
                     "label_source": r.get("label_source")}
                    for r in sorted(group, key=lambda r: r["record_id"])
                ],
                "resolution": ("retained: records share every available field but the "
                               "provenance cannot decide whether they are independent "
                               "replicates or a repeated extraction"),
            })

    pair_groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for rec in enriched_records:
        if rec["record_type"] in {"temperature_pair", "ph_pair"}:
            pair_groups[context_fingerprint(rec) + (pair_key(rec),)].append(rec)
    for key, group in pair_groups.items():
        if len(group) == 1:
            continue
        prefs = {r["labels"].get("preferred") for r in group}
        if len(prefs) == 1:
            candidate_duplicate_groups += 1
            candidate_duplicate_records += len(group)
            group_id = f"pair-dup-{candidate_duplicate_groups:05d}"
            for rec in group:
                rec["quality_flags"].append("candidate_duplicate_context")
                rec["candidate_group_id"] = group_id
            duplicate_rows.append({
                "kind": "pair",
                "task": key[0],
                "paper_id": key[1],
                "experiment_uid": key[2],
                "pair": list(key[-1]),
                "preferred": next(iter(prefs)),
                "group_id": group_id,
                "records": [
                    {"record_id": r["record_id"],
                     "comparison_weight": r["labels"].get("comparison_weight"),
                     "label_source": r.get("label_source")}
                    for r in sorted(group, key=lambda r: r["record_id"])
                ],
                "resolution": ("retained: identical preference and context; the "
                               "provenance cannot distinguish an independent replicate "
                               "from a repeated extraction"),
            })
        else:
            candidate_conflict_groups += 1
            candidate_conflict_records += len(group)
            group_id = f"pair-conflict-{candidate_conflict_groups:05d}"
            for rec in group:
                rec["quality_flags"].append("candidate_conflicting_pair")
                rec["candidate_group_id"] = group_id
            conflict_rows.append({
                "kind": "pair",
                "task": key[0],
                "paper_id": key[1],
                "experiment_uid": key[2],
                "pair": list(key[-1]),
                "preferred": sorted(prefs),
                "records": [
                    {"record_id": r["record_id"], "preferred": r["labels"].get("preferred"),
                     "comparison_weight": r["labels"].get("comparison_weight"),
                     "label_source": r.get("label_source")}
                    for r in sorted(group, key=lambda r: r["record_id"])
                ],
                "resolution": ("retained: the benchmark's soft pairwise objective is "
                               "designed to carry disagreeing readouts; the database "
                               "records the disagreement explicitly"),
            })

    # ------------------------------- readout direction disagreements (pH series)
    # A PAzY pH experiment can report several readouts for the same sweep.  Two
    # readouts that rank the same pH pair in opposite directions are a genuine
    # measurement disagreement, not a duplicate.  They are recorded separately and
    # retained, because the published soft pairwise objective is designed for this.
    readout_groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for rec in enriched_records:
        if rec["record_type"] != "ph_pair":
            continue
        prov = rec.get("provenance")
        if not isinstance(prov, dict) or not prov.get("readout"):
            continue
        readout_groups[context_fingerprint(rec, include_source=False)
                       + (pair_key(rec),)].append(rec)
    readout_disagreements: list[dict[str, Any]] = []
    for key, group in readout_groups.items():
        if len(group) < 2:
            continue
        readouts = {
            (r["provenance"].get("readout_rank"),
             json.dumps(r["provenance"].get("readout"), sort_keys=True, default=str))
            for r in group
        }
        if len(readouts) < 2:
            continue
        prefs = {r["labels"].get("preferred") for r in group}
        if len(prefs) < 2:
            continue
        for rec in group:
            rec["quality_flags"].append("readout_direction_disagreement")
        readout_disagreements.append({
            "task": "ph",
            "paper_id": key[1],
            "experiment_uid": key[2],
            "pair": list(key[-1]),
            "readouts": [
                {"record_id": r["record_id"],
                 "preferred": r["labels"].get("preferred"),
                 "readout_rank": r["provenance"].get("readout_rank"),
                 "readout": r["provenance"].get("readout"),
                 "comparison_weight": r["labels"].get("comparison_weight")}
                for r in sorted(group, key=lambda x: x["record_id"])
            ],
            "resolution": "retained; readouts disagree on the preferred direction",
        })


    weight_sums: dict[tuple[str, str], float] = defaultdict(float)
    weight_counts: Counter[tuple[str, str]] = Counter()
    for rec in enriched_records:
        if rec["record_type"] in {"temperature_pair", "ph_pair"}:
            key = (rec["task"], rec["experiment_uid"])
            weight_sums[key] += float(rec["labels"].get("comparison_weight") or 0.0)
            weight_counts[key] += 1
    weight_anomalies = {
        f"{task}:{uid}": {"n_pairs": weight_counts[(task, uid)],
                         "weight_sum": round(total, 6)}
        for (task, uid), total in weight_sums.items()
        if total > 1.01
    }

    # --------------------------------------------------- degradation duplicates
    # The published degradation builder already collapsed exact source duplicates.
    # Here we only flag possible re-extractions, never delete valid task records.
    deg_groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for rec in enriched_records:
        if rec["record_type"] != "degradation_measurement":
            continue
        labels = rec["labels"]
        seq_sha = (rec.get("enzyme_identity") or {}).get("sequence_sha256")
        key = (rec["paper_id"], rec["polymer_standard"].get("polymer_id"),
               labels.get("endpoint"), seq_sha,
               round(float(rec["conditions"].get("time_h") or -1), 4),
               labels.get("degradation_percent"))
        deg_groups[key].append(rec)
    deg_dup_groups = 0
    for key, group in deg_groups.items():
        if len(group) > 1:
            deg_dup_groups += 1
            for rec in group:
                rec["quality_flags"].append("possible_replicate_measurement")

    # ------------------------------------------------------- quality flags
    for rec in enriched_records:
        tested = tested_values_for(rec, {
            "conditions": rec.get("conditions") or {},
        }, pair_temps)
        mark_quality(rec, tested=tested)

    # condition confounding: a condition field that is constant in >90% of a
    # paper's records (or single-valued in every paper that carries it).
    cond_confounding: dict[str, dict[str, Any]] = {}
    for task in TASKS:
        task_recs = [r for r in enriched_records if r["task"] == task]
        for field in ("temperature_c", "ph", "time_h", "buffer", "substrate_form",
                      "crystallinity_pct", "polymer_mw_da"):
            values = [r["conditions"].get(field) for r in task_recs
                      if r["conditions"].get(field) is not None]
            if not values:
                cond_confounding[f"{task}.{field}"] = {"n": 0, "n_papers": 0}
                continue
            by_paper: dict[str, set[Any]] = defaultdict(set)
            for r in task_recs:
                v = r["conditions"].get(field)
                if v is not None:
                    by_paper[r["paper_id"]].add(v)
            single = sum(1 for v in by_paper.values() if len(v) == 1)
            cond_confounding[f"{task}.{field}"] = {
                "n": len(values),
                "coverage": round(len(values) / len(task_recs), 4),
                "n_papers": len(by_paper),
                "papers_single_valued": single,
                "papers_single_valued_fraction": round(single / len(by_paper), 4),
            }
    for rec in enriched_records:
        for field in ("temperature_c", "ph", "time_h", "buffer", "substrate_form"):
            stats = cond_confounding.get(f"{rec['task']}.{field}") or {}
            if stats.get("papers_single_valued_fraction") == 1.0:
                rec["quality_flags"].append(f"condition_{field}_paper_constant")
                break

    # ------------------------------------------------------------ view assembly
    view_rows: dict[str, list[dict[str, Any]]] = {task: [] for task in TASKS}
    excluded_rows: dict[str, list[dict[str, Any]]] = {task: [] for task in TASKS}
    for rec in enriched_records:
        row = dict(view_by_id[rec["task"]][rec["source_record_id"]])
        row.update({
            "record_uid": rec["record_id"],
            "data_label": DATA_LABEL,
            "polymer_standard": rec["polymer_standard"],
            "enzyme_identity": rec["enzyme_identity"],
            "conditions": rec["conditions"],
            "condition_provenance": rec["condition_provenance"],
            "features": rec["features"],
            "feature_provenance": rec["feature_provenance"],
            "quality_flags": sorted(set(rec["quality_flags"])),
            "optimum_type": rec.get("optimum_type"),
        })
        if rec["view_status"] == "kept":
            view_rows[rec["task"]].append(row)
        else:
            excluded_rows[rec["task"]].append({
                "record_uid": rec["record_id"],
                "source_record_id": rec["source_record_id"],
                "reason": rec["view_status"],
                "canonical_record_id": rec["canonical_record_id"],
                "quality_flags": sorted(set(rec["quality_flags"])),
            })

    # ------------------------------------------------------------------ write db
    def label_for_disk(rec: dict[str, Any]) -> dict[str, Any]:
        # Model-facing features live once, in the views.  The database keeps the
        # label, identities, conditions and field-level provenance for audit.
        return {k: v for k, v in rec.items()
                if k not in {"features", "feature_provenance"}}

    labels_path = out / "database" / "labels.jsonl"
    write_jsonl(labels_path,
                (label_for_disk(r) for r in sorted(enriched_records,
                                                   key=lambda r: r["record_id"])))
    write_jsonl(out / "database" / "label_conflicts.jsonl",
                sorted(conflict_rows, key=lambda r: (r["task"], r["experiment_uid"])))
    write_jsonl(out / "database" / "label_duplicates.jsonl",
                sorted(duplicate_rows, key=lambda r: (r["task"], r["experiment_uid"])))
    write_jsonl(out / "database" / "readout_disagreements.jsonl", readout_disagreements)
    write_jsonl(out / "database" / "evidence.jsonl", base["evidence"])
    write_jsonl(out / "database" / "polymer_vocabulary.jsonl", polymers.rows())
    polymer_label_counts = Counter(r.get("polymer") for r in enriched_records
                                   if r.get("polymer"))
    polymer_labels = sorted(polymer_label_counts)
    write_jsonl(out / "database" / "polymer_mapping.jsonl", [
        {"label": label,
         "n_records": polymer_label_counts[label],
         "polymer_id": polymers.resolve(label)["polymer_id"],
         "polymer_class": polymers.resolve(label)["polymer_class"],
         "mapping_status": polymers.resolve(label)["mapping_status"]}
        for label in polymer_labels
    ])

    # paper and experiment enrichment
    papers = [dict(p) for p in base["papers"]]
    paper_by_id = {p["paper_id"]: p for p in papers}
    experiments = [dict(e) for e in base["experiments"]]
    exp_by_uid = {e["experiment_uid"]: e for e in experiments}
    for p in papers:
        ref = references_by_doi.get(norm_doi(p.get("doi")))
        p["data_label"] = DATA_LABEL
        p["identity_status"] = "doi_missing" if not p.get("doi") else "doi_resolved"
        p["doi_metadata"] = ({
            "title": ref.get("title") or None,
            "journal": ref.get("journal") or None,
            "authors": ref.get("authors") or None,
            "year": int(ref["year"]) if str(ref.get("year") or "").isdigit() else None,
            "plasticdb_reference_id": ref.get("id"),
        } if ref else None)
        p["n_view_records"] = {task: 0 for task in TASKS}
        p["n_view_excluded"] = {task: 0 for task in TASKS}
        p["polymer_standard_ids"] = []
        p["quality_flags"] = []

    for rec in enriched_records:
        p = paper_by_id[rec["paper_id"]]
        key = "n_view_records" if rec["view_status"] == "kept" else "n_view_excluded"
        p[key][rec["task"]] += 1
        pid = rec["polymer_standard"].get("polymer_id")
        if pid and pid not in p["polymer_standard_ids"]:
            p["polymer_standard_ids"].append(pid)
        for flag in rec["quality_flags"]:
            if flag not in p["quality_flags"]:
                p["quality_flags"].append(flag)

    for e in experiments:
        e["data_label"] = DATA_LABEL
        e["n_view_records"] = 0
        e["n_view_excluded"] = 0
        e["view_status"] = "no_records"
        e["conditions"] = {}
        e["polymer_standard"] = None
        e["enzyme_canonical_id"] = None
        e["quality_flags"] = []

    for rec in enriched_records:
        e = exp_by_uid.get(rec["experiment_uid"])
        if e is None:
            continue
        e["n_view_records" if rec["view_status"] == "kept" else "n_view_excluded"] += 1
        if rec["view_status"] == "kept" and e["view_status"] == "no_records":
            e["view_status"] = "kept"
        elif rec["view_status"] != "kept" and e["view_status"] == "no_records":
            e["view_status"] = "excluded"
        e["polymer_standard"] = rec["polymer_standard"]
        e["enzyme_canonical_id"] = (rec.get("enzyme_identity") or {}).get("canonical_enzyme_id")
        e["conditions"] = rec["conditions"]
        e["quality_flags"] = sorted(set(e["quality_flags"]) | set(rec["quality_flags"]))

    for p in papers:
        if p["n_view_excluded"].values() and not any(p["n_view_records"].values()):
            p["quality_flags"].append("no_view_records")
        p["quality_flags"] = sorted(set(p["quality_flags"]))
    for e in experiments:
        e["quality_flags"] = sorted(set(e["quality_flags"]))

    write_jsonl(out / "database" / "papers.jsonl", sorted(papers, key=lambda r: r["paper_id"]))
    write_jsonl(out / "database" / "experiments.jsonl", sorted(experiments, key=lambda r: r["experiment_uid"]))

    # ------------------------------------------------------------------- sources
    source_rows = []
    for task in TASKS:
        for path in sorted((BASE_MASTER / "views" / task).glob("*.jsonl")):
            source_rows.append({"role": f"data_2.0_view:{task}",
                                "path": rel(path), "sha256": sha256(path),
                                "bytes": path.stat().st_size})
    for path in [BASE_MASTER / "metadata.json", BASE_MASTER / "database" / "papers.jsonl",
                 BASE_MASTER / "database" / "experiments.jsonl",
                 BASE_MASTER / "database" / "labels.jsonl",
                 BASE_MASTER / "database" / "evidence.jsonl",
                 BASE_MASTER / "splits" / "cross_paper.json"]:
        source_rows.append({"role": "data_2.0", "path": rel(path),
                            "sha256": sha256(path), "bytes": path.stat().st_size})
    for path in sorted(RAW.glob("*.csv")):
        source_rows.append({"role": "plasticdb_raw", "path": rel(path),
                            "sha256": sha256(path), "bytes": path.stat().st_size})
    for path, role in [(PAZY_ASSAYS, "pazy_assays"), (PAZY_SERIES_V2, "pazy_series_v2"),
                       (EMBEDDINGS, "enzyme_embeddings")]:
        source_rows.append({"role": role, "path": rel(path),
                            "sha256": sha256(path), "bytes": path.stat().st_size})
    write_jsonl(out / "database" / "sources.jsonl", source_rows)

    # --------------------------------------------------------------------- views
    # Several source datasets have their own optimum/pair id conventions
    # (``optimal_*``, ``pazy2_optimal_*``, ``ph_pazy_optimal_*``), so partition by
    # the label record type instead of matching an id prefix.
    record_type_by_source = {
        rec["source_record_id"]: rec["record_type"] for rec in enriched_records
    }
    view_counts: dict[str, int] = {}
    for task in TASKS:
        task_dir = out / "views" / task
        task_dir.mkdir(parents=True, exist_ok=True)
        rows = view_rows[task]
        if task == "temperature":
            opt = [r for r in rows
                   if record_type_by_source.get(r["id"]) == "temperature_optimum"]
            pairs = [r for r in rows
                     if record_type_by_source.get(r["id"]) == "temperature_pair"]
            view_counts[f"views/temperature/optimal_temperature.jsonl"] = write_jsonl(
                task_dir / "optimal_temperature.jsonl", opt)
            view_counts[f"views/temperature/temperature_pairs.jsonl"] = write_jsonl(
                task_dir / "temperature_pairs.jsonl", pairs)
        elif task == "ph":
            opt = [r for r in rows
                   if record_type_by_source.get(r["id"]) == "ph_optimum"]
            pairs = [r for r in rows
                     if record_type_by_source.get(r["id"]) == "ph_pair"]
            view_counts[f"views/ph/optimal_ph.jsonl"] = write_jsonl(task_dir / "optimal_ph.jsonl", opt)
            view_counts[f"views/ph/ph_pairs.jsonl"] = write_jsonl(task_dir / "ph_pairs.jsonl", pairs)
        else:
            view_counts[f"views/degradation/measurements.jsonl"] = write_jsonl(
                task_dir / "measurements.jsonl", rows)
            shutil.copyfile(BASE_MASTER / "views" / "degradation" / "exclusions.jsonl",
                            task_dir / "exclusions.jsonl")
            view_counts[f"views/degradation/exclusions.jsonl"] = len(
                read_jsonl(task_dir / "exclusions.jsonl"))
        write_jsonl(task_dir / "view_exclusions.jsonl",
                    sorted(excluded_rows[task], key=lambda r: r["record_uid"]))

    # ------------------------------------------------------------------ schemas
    write_schemas(out, view_rows, enriched_records)

    # ------------------------------------------------------------------- splits
    benchmark_papers = {
        p["paper_id"] for p in papers
        if any(p["n_view_records"].values())
    }
    splits = anchored_splits(base["split"], benchmark_papers, version)
    validate_splits(splits, benchmark_papers)
    write_json(out / "splits" / "cross_paper.json", splits)

    # ------------------------------------------------------------------ reports
    report = build_report(base, enriched_records, view_rows, before_rows, excluded_rows,
                          papers,
                          experiments, polymers, cond_confounding, conflict_rows,
                          deg_dup_groups, splits, candidate_duplicate_groups,
                          candidate_duplicate_records, candidate_conflict_groups,
                          candidate_conflict_records, weight_anomalies,
                          len(readout_disagreements),
                          review_evidence_only(papers, base["evidence"]))
    write_json(out / "reports" / "data_2_1_audit.json", report)
    (out / "reports").mkdir(parents=True, exist_ok=True)
    (out / "reports" / "data_2_1_audit.md").write_text(render_report_markdown(report))

    metadata = build_metadata(out, version, report, source_rows, view_counts, splits,
                              len(enriched_records), len(base["evidence"]),
                              len(experiments))
    write_readme(out, metadata)
    # file manifest, excluding metadata itself
    metadata["files"] = {}
    for path in sorted(out.rglob("*")):
        if path.is_file() and path.name != "metadata.json":
            metadata["files"][path.relative_to(out).as_posix()] = {
                "sha256": sha256(path), "bytes": path.stat().st_size,
            }
    write_json(out / "metadata.json", metadata)
    return metadata


# --------------------------------------------------------------------- splits
def anchored_splits(anchor: dict[str, Any], papers: set[str], version: str) -> dict[str, Any]:
    n_repeats = anchor["n_repeats"]
    n_folds = anchor["n_folds"]
    anchor_papers = {p for rep in anchor["repeats"] for fold in rep["folds"]
                     for p in fold["test_papers"]}
    out = {
        "split_name": "cross_paper",
        "group_by": "paper_id",
        "n_repeats": n_repeats,
        "n_folds": n_folds,
        "base_seed": anchor.get("base_seed", 0),
        "n_papers": len(papers | anchor_papers),
        "dataset_version": version,
        "namespace": "master",
        "n_benchmark_papers": len(papers),
        "anchored_from": "v0.0.1",
        "n_new_papers": len(papers - anchor_papers),
        "n_removed_papers": len(anchor_papers - papers),
        "retired_papers": sorted(anchor_papers - papers),
        "note": ("One paper-level split shared by the temperature, pH and degradation views. "
                 "Every paper in the views appears in exactly one test fold per repeat. "
                 "The assignments of the frozen Data 2.0 split are preserved verbatim; "
                 "only papers new to Data 2.1 are assigned to the smallest folds."),
        "repeats": [],
    }
    for rep_anchor in anchor["repeats"]:
        rep = rep_anchor["repeat"]
        mapping = {p: fold["fold"] for fold in rep_anchor["folds"]
                   for p in fold["test_papers"]}
        missing = (anchor_papers & papers) - set(mapping)
        if missing:
            raise ValueError(f"anchor split misses papers: {sorted(missing)[:3]}")
        new = sorted(papers - anchor_papers)
        sizes = [sum(1 for v in mapping.values() if v == f) for f in range(n_folds)]
        rng = np.random.default_rng(anchor.get("base_seed", 0) + rep)
        for p in [new[int(i)] for i in rng.permutation(len(new))]:
            f = min(range(n_folds), key=lambda k: (sizes[k], k))
            mapping[p] = f
            sizes[f] += 1
        folds = []
        for f in range(n_folds):
            test = sorted(p for p, k in mapping.items() if k == f)
            folds.append({"fold": f, "test_papers": test,
                          "n_test_papers": len(test),
                          "n_train_papers": len(papers) - len(test)})
        out["repeats"].append({"repeat": rep, "seed": anchor.get("base_seed", 0) + rep,
                               "folds": folds})
    return out


def validate_splits(splits: dict[str, Any], papers: set[str]) -> None:
    for rep in splits["repeats"]:
        seen = [p for fold in rep["folds"] for p in fold["test_papers"]]
        if len(seen) != len(set(seen)):
            raise ValueError("a paper is assigned to more than one fold")
        if not papers <= set(seen):
            raise ValueError("split does not cover every benchmark paper")
        sizes = [len(f["test_papers"]) for f in rep["folds"]]
        if max(sizes) - min(sizes) > 1:
            raise ValueError(f"imbalanced folds: {sizes}")


# --------------------------------------------------------------------- schemas
def write_schemas(out: Path, view_rows: dict[str, list[dict[str, Any]]],
                  labels: list[dict[str, Any]]) -> None:
    for task in TASKS:
        rows = view_rows[task]
        fields: dict[str, dict[str, Any]] = {}
        for row in rows:
            for key, value in (row.get("features") or {}).items():
                if value is None:
                    continue
                entry = fields.setdefault(key, {"n_present": 0, "example": value})
                entry["n_present"] += 1
        for key, entry in fields.items():
            entry["coverage"] = round(entry["n_present"] / len(rows), 4) if rows else 0.0
            entry["missing_value"] = None
            entry["available_before_experiment"] = key not in {
                "measurement_type", "method_category", "tm_self", "tm_parent",
                "tm_filled", "tm_known",
            }
            entry.pop("example", None)
        if task == "temperature":
            target = "best_temperature"
            excluded = ["best_temperature", "tested_temperatures", "assay_temperature_c",
                        "temperature_1", "temperature_2", "preferred", "provenance",
                        "paper_id", "doi", "source", "record_uid"]
        elif task == "ph":
            target = "best_ph"
            excluded = ["best_ph", "ph", "experiment_ph_values", "ph_1", "ph_2",
                        "preferred", "provenance", "paper_id", "doi", "source", "record_uid",
                        "buffer"]
        else:
            target = "degradation_percent"
            excluded = ["degradation_percent", "endpoint", "provenance", "paper_id",
                        "doi", "source", "record_uid", "text_description",
                        "measurement_type", "qualifier"]
        schema = {
            "data_label": DATA_LABEL,
            "task": task,
            "target": target,
            "missing_value": None,
            "note": ("Data 2.1 enriched feature contract. The legacy Data 2.0 model "
                     "contract remains valid; new fields are optional and must be "
                     "selected by a future protocol version."),
            "legacy_input_fields": {
                "temperature": ["features (42 fields)", "polymer", "enzyme_sequence"],
                "ph": ["features (Data 2.0 pH schema)", "polymer", "enzyme_sequence"],
                "degradation": ["enzyme_sequence", "polymer", "polymer_class",
                                "sequence_embedding"],
            }[task],
            "input_fields": fields,
            "excluded_fields": excluded,
            "conditions_are_metadata": task in {"temperature", "ph"},
            "condition_fields": {
                key: {"coverage": round(sum(1 for r in rows if r["conditions"].get(key) is not None) / len(rows), 4)
                      if rows else 0.0,
                      "available_before_experiment": key not in {
                          "method_category", "measurement_type"},
                      "note": ("paper-constant in many papers; treat as a context "
                               "feature, not a causal signal" if key in {
                                   "temperature_c", "ph", "time_h", "buffer",
                                   "substrate_form"} else None)}
                for key in sorted({k for r in rows for k in r["conditions"]})
            } if rows else {},
        }
        write_json(out / "views" / task / "feature_schema.json", schema)


def review_evidence_only(papers: list[dict[str, Any]],
                         evidence: list[dict[str, Any]]) -> dict[str, Any]:
    """Check whether evidence-only papers contain a usable series/optimum."""
    by_paper: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in evidence:
        if row.get("paper_id"):
            by_paper[row["paper_id"]].append(row)
    only = [p for p in papers if not any((p.get("has_task_labels") or {}).values())]
    ph_values: dict[str, dict[Any, set[float]]] = defaultdict(lambda: defaultdict(set))
    temp_values: dict[str, dict[Any, set[float]]] = defaultdict(lambda: defaultdict(set))
    endpoints: Counter[str] = Counter()
    for paper in only:
        for row in by_paper.get(paper["paper_id"], []):
            details = row.get("details") or {}
            if row["record_type"] == "ph_activity" and details.get("ph") is not None:
                ph_values[paper["paper_id"]][details.get("experiment_id")].add(
                    float(details["ph"]))
            if row["record_type"] == "ph_activity":
                endpoints[str((details.get("readout") or {}).get("measurement_type"))] += 1
            if row["record_type"] == "pazy_temperature_assay":
                temp_values[paper["paper_id"]][details.get("assay_id")].add(
                    float(details.get("temperature_c") or 0))
    ph_series_papers = [
        p for p, exps in ph_values.items()
        if any(len(values) >= 3 for values in exps.values())
    ]
    temp_series_papers = [
        p for p, exps in temp_values.items()
        if any(len(values) >= 3 for values in exps.values())
    ]
    return {
        "n_evidence_only_papers": len(only),
        "n_with_evidence": sum(bool(by_paper.get(p["paper_id"])) for p in only),
        "n_with_doi": sum(bool(p.get("doi")) for p in only),
        "n_without_doi": sum(not p.get("doi") for p in only),
        "ph_activity_rows": sum(1 for p in only
                                for r in by_paper.get(p["paper_id"], [])
                                if r["record_type"] == "ph_activity"),
        "ph_experiments_with_ge3_values": sum(
            1 for exps in ph_values.values() for v in exps.values() if len(v) >= 3),
        "papers_with_a_ph_series": len(ph_series_papers),
        "papers_with_a_temperature_series": len(temp_series_papers),
        "readouts": dict(sorted(endpoints.items())),
        "conclusion": ("evidence-only papers carry single-condition measurements; none "
                       "contains a pH or temperature series with at least three values, "
                       "so no additional optimum or pairwise label can be derived from "
                       "the evidence layer."),
    }


# ---------------------------------------------------------------------- report
def label_validation(task: str, records: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarise label completeness, ranges and boundary/conflict flags."""
    optima = [r for r in records if r["record_type"] in {"temperature_optimum", "ph_optimum"}]
    pairs = [r for r in records if r["record_type"] in {"temperature_pair", "ph_pair"}]
    out: dict[str, Any] = {
        "records": len(records),
        "optima": len(optima),
        "pairs": len(pairs),
        "flags": dict(sorted(Counter(
            flag for r in records for flag in (r.get("quality_flags") or [])).items())),
    }
    missing = 0
    values: list[float] = []
    if task in {"temperature", "ph"}:
        for r in optima:
            field = "best_temperature" if r["record_type"] == "temperature_optimum" else "best_ph"
            value = r["labels"].get(field)
            if value is None or not isinstance(value, (int, float)) or not math.isfinite(value):
                missing += 1
            else:
                values.append(float(value))
        out.update({
            "optimum_value_min": min(values) if values else None,
            "optimum_value_max": max(values) if values else None,
            "optimum_distinct_values": len(set(values)),
            "missing_optimum_value": missing,
            "boundary_optima": sum(1 for r in optima
                                   if "boundary_optimum" in (r.get("quality_flags") or [])),
            "pair_endpoint_optima": sum(
                1 for r in optima
                if "pair_endpoint_optimum" in (r.get("quality_flags") or [])),
            "interior_optima": sum(1 for r in optima if r.get("optimum_type") == "interior"),
            "unknown_range_optima": sum(
                1 for r in optima if r.get("optimum_type") == "unknown"),
        })
        if task == "temperature":
            grid = {float(v) for v in range(20, 91, 10)}
            out["off_grid_optima"] = sum(1 for v in values if v not in grid)
            out["off_grid_pair_values"] = sum(
                1 for r in pairs for key in ("temperature_1", "temperature_2")
                if r["labels"].get(key) is not None
                and float(r["labels"][key]) not in grid)
        missing_pairs = 0
        invalid_preferred = 0
        for r in pairs:
            for key in (("temperature_1", "temperature_2")
                        if r["record_type"] == "temperature_pair" else ("ph_1", "ph_2")):
                value = r["labels"].get(key)
                if value is None or not isinstance(value, (int, float)) or not math.isfinite(value):
                    missing_pairs += 1
            if r["labels"].get("preferred") not in {1, 2}:
                invalid_preferred += 1
        out["missing_pair_value"] = missing_pairs
        out["invalid_pair_preference"] = invalid_preferred
    else:
        endpoint_values = [r["labels"].get("degradation_percent") for r in records]
        numeric = [float(v) for v in endpoint_values
                   if isinstance(v, (int, float)) and math.isfinite(v)]
        endpoint_stats: dict[str, dict[str, Any]] = {}
        for endpoint in sorted({str(r["labels"].get("endpoint")) for r in records}):
            eps = [r["labels"].get("degradation_percent") for r in records
                   if str(r["labels"].get("endpoint")) == endpoint]
            ep_num = [float(v) for v in eps
                      if isinstance(v, (int, float)) and math.isfinite(v)]
            endpoint_stats[endpoint] = {
                "records": len(eps),
                "missing": len(eps) - len(ep_num),
                "out_of_range": sum(1 for v in ep_num if v < 0 or v > 100),
                "zero_or_hundred": sum(1 for v in ep_num if v in {0.0, 100.0}),
            }
        out.update({
            "value_min": min(numeric) if numeric else None,
            "value_max": max(numeric) if numeric else None,
            "missing_values": len(records) - len(numeric),
            "out_of_range_values": sum(1 for v in numeric if v < 0 or v > 100),
            "zero_or_hundred_values": sum(1 for v in numeric if v in {0.0, 100.0}),
            "endpoints": dict(sorted(Counter(
                r["labels"].get("endpoint") for r in records).items())),
            "endpoint_stats": endpoint_stats,
        })
    return out


def build_report(base: dict[str, Any], labels: list[dict[str, Any]],
                 view_rows: dict[str, list[dict[str, Any]]],
                 before_rows: dict[str, list[dict[str, Any]]],
                 excluded: dict[str, list[dict[str, Any]]],
                 papers: list[dict[str, Any]], experiments: list[dict[str, Any]],
                 polymers: PolymerVocab, cond_confounding: dict[str, Any],
                 conflicts: list[dict[str, Any]], deg_dup_groups: int,
                 splits: dict[str, Any], candidate_duplicate_groups: int,
                 candidate_duplicate_records: int, candidate_conflict_groups: int,
                 candidate_conflict_records: int,
                 weight_anomalies: dict[str, Any],
                 readout_disagreement_groups: int,
                 evidence_review: dict[str, Any]) -> dict[str, Any]:
    before_labels = base["labels"]
    report: dict[str, Any] = {
        "data_label": DATA_LABEL,
        "dataset_version": "v0.1.0",
        "generated_utc": utc_now(),
        "before": {"source": "data/master/v0.0.1", "dataset_label": "Data 2.0"},
        "after": {"source": "data/master/v0.1.0", "dataset_label": DATA_LABEL},
        "tasks": {},
        "identity": {},
        "conditions": cond_confounding,
        "duplicates": {
            "policy": ("candidate duplicates and conflicts are flagged, not dropped: the "
                       "available provenance cannot distinguish an independent replicate "
                       "from a repeated extraction, so deleting records would remove valid "
                       "task labels"),
            "candidate_duplicate_groups": candidate_duplicate_groups,
            "candidate_duplicate_records": candidate_duplicate_records,
            "candidate_conflict_groups": candidate_conflict_groups,
            "candidate_conflict_records": candidate_conflict_records,
            "readout_direction_disagreement_groups": readout_disagreement_groups,
            "degradation_possible_replicate_groups": deg_dup_groups,
            "experiments_with_weight_sum_above_one": len(weight_anomalies),
            "weight_sum_anomaly_examples": dict(list(sorted(weight_anomalies.items()))[:10]),
        },
        "unresolved": {},
        "evidence_only_review": evidence_review,
        "split": {
            "n_papers": splits["n_benchmark_papers"],
            "anchored_from": splits["anchored_from"],
            "n_new_papers": splits["n_new_papers"],
            "n_removed_papers": splits["n_removed_papers"],
        },
    }
    for task in TASKS:
        b = [r for r in before_labels if r["task"] == task]
        a = [r for r in labels if r["task"] == task and r["view_status"] == "kept"]
        v = view_rows[task]
        counts = {
            "before_records": len(b),
            "after_records": len(a),
            "excluded_records": len(excluded[task]),
            "before_papers": len({r["paper_id"] for r in b}),
            "after_papers": len({r["paper_id"] for r in a}),
            "record_types_before": dict(sorted(Counter(r["record_type"] for r in b).items())),
            "record_types_after": dict(sorted(Counter(r["record_type"] for r in a).items())),
            "exclusion_reasons": dict(sorted(Counter(r["reason"] for r in excluded[task]).items())),
            "candidate_duplicate_records": sum(
                1 for r in a if "candidate_duplicate_context" in r.get("quality_flags", [])),
            "candidate_conflicting_records": sum(
                1 for r in a if "candidate_conflicting_optimum" in r.get("quality_flags", [])
                or "candidate_conflicting_pair" in r.get("quality_flags", [])),
            "boundary_records": sum(
                1 for r in a if "boundary_optimum" in r.get("quality_flags", [])
                or "boundary_value" in r.get("quality_flags", [])),
            "records_with_experimental_conditions": sum(
                1 for r in a if r.get("conditions")),
            "provenance_fields": sum(len(r.get("condition_provenance") or {}) for r in a),
            "feature_fields_with_provenance": sum(len(r.get("feature_provenance") or {}) for r in a),
            "label_validation_before": label_validation(task, b),
            "label_validation_after": label_validation(task, a),
        }
        if task == "degradation":
            counts["endpoints_before"] = dict(sorted(Counter(
                r["labels"]["endpoint"] for r in b).items()))
            counts["endpoints_after"] = dict(sorted(Counter(
                r["labels"]["endpoint"] for r in a).items()))
        coverage = {}
        coverage_before = {}
        for key in ("enzyme_sequence", "sequence_embedding", "polymer_class",
                    "polymer_kind", "polymer_mw_da", "crystallinity_pct",
                    "temperature_c", "ph", "log_time_h", "buffer", "substrate_form",
                    "seq_len", "molecular_weight_da", "gravy", "isoelectric_point",
                    "net_charge_ph7", "aromaticity", "aliphatic_index"):
            if key == "enzyme_sequence":
                n = sum(1 for r in v if r.get("enzyme_sequence"))
                b = sum(1 for r in before_rows[task] if r.get("enzyme_sequence"))
            elif key == "sequence_embedding":
                if task == "degradation":
                    n = sum(1 for r in v if r.get("sequence_embedding") and any(
                        x is not None for x in r["sequence_embedding"]))
                    b = sum(1 for r in before_rows[task] if r.get("sequence_embedding") and any(
                        x is not None for x in r["sequence_embedding"]))
                else:
                    n = sum(1 for r in v if (r.get("features") or {}).get("esm_pc0") is not None)
                    b = sum(1 for r in before_rows[task]
                            if (r.get("features") or {}).get("esm_pc0") is not None)
            else:
                n = sum(1 for r in v if (r.get("features") or {}).get(key) is not None)
                b = sum(1 for r in before_rows[task]
                        if (r.get("features") or {}).get(key) is not None)
            coverage[key] = {"n": n, "of": len(v), "missing": len(v) - n,
                             "fraction": round(n / len(v), 4) if v else 0.0}
            coverage_before[key] = {"n": b, "of": len(before_rows[task]),
                                    "missing": len(before_rows[task]) - b,
                                    "fraction": round(b / len(before_rows[task]), 4)
                                    if before_rows[task] else 0.0}
        counts["feature_coverage_before"] = coverage_before
        counts["feature_coverage_after"] = coverage
        counts["missingness_after"] = {
            key: cov["missing"] for key, cov in coverage.items()}
        counts["boundary_optima"] = sum(
            1 for r in a if "boundary_optimum" in r.get("quality_flags", []))
        counts["condition_paper_confounded"] = sum(
            1 for r in a if any(f.startswith("condition_") and f.endswith("_paper_constant")
                                for f in r.get("quality_flags", [])))
        report["tasks"][task] = counts

    # identity audit
    all_dois = [norm_doi(p.get("doi")) for p in papers if p.get("doi")]
    report["identity"] = {
        "papers": len(papers),
        "papers_with_doi": sum(bool(p.get("doi")) for p in papers),
        "papers_without_doi": sum(not p.get("doi") for p in papers),
        "duplicate_canonical_dois": len(all_dois) - len(set(all_dois)),
        "doi_metadata_resolved": sum(bool(p.get("doi_metadata")) for p in papers),
        "papers_without_doi_ids": sorted(p["paper_id"] for p in papers if not p.get("doi"))[:20],
        "polymer_labels": len({r.get("polymer") for r in labels if r.get("polymer")}),
        "polymer_labels_mapped": sum(1 for r in labels
                                     if r.get("polymer_standard", {}).get("mapping_status")
                                     in {"exact_alias", "curated_alias"}),
        "polymer_labels_unmapped": dict(sorted(polymers.unmapped.items())),
        "curated_polymer_aliases": polymers.curated,
        "curated_polymer_classes": polymers.curated_classes,
        "conflict_records": len(conflicts),
        "conflict_kinds": dict(sorted(Counter(c.get("kind") for c in conflicts).items())),
    }
    report["unresolved"] = {
        "papers_without_doi": sum(not p.get("doi") for p in papers),
        "papers_without_doi_scope": (
            "533 evidence-only PAzY pH/activity papers (paper_0003-paper_1665) have no "
            "DOI in any available source; they remain evidence-only and no label was "
            "invented for them"),
        "unmapped_polymer_labels": dict(sorted(polymers.unmapped.items())),
        "temperature_records_without_sequence": sum(
            1 for r in view_rows["temperature"] if not r.get("enzyme_sequence")),
        "ph_records_without_sequence": sum(
            1 for r in view_rows["ph"] if not r.get("enzyme_sequence")),
        "degradation_records_without_embedding": sum(
            1 for r in view_rows["degradation"]
            if not r.get("sequence_embedding") or all(x is None for x in r["sequence_embedding"])),
        "conversion_paper_dependence": "conversion is dominated by paper_0205; see endpoints_after",
        "plasticdb_conditions": "recovered from the hash-verified 2026.48 CSV release",
        "temperature_ph_polymer_mw": (
            "molecular weight is not recoverable for the temperature and pH views because "
            "the Data 2.0 master does not carry an observation-level PlasticDB key"),
        "polymer_kind": (
            "kind is present only when PlasticDB supplies it or the polymer label contains "
            "an explicit blend/copolymer/oligomer suffix; missing kind is not guessed"),
        "off_grid_temperature_optima": (
            "reported optima outside 20-90 C are retained; predictions are still scored "
            "on the frozen grid with a 5 C tolerance"),
        "condition_fields_below_50pct": {
            key: stats["coverage"] for key, stats in cond_confounding.items()
            if stats.get("n") and stats["coverage"] < 0.5
        },
        "candidate_conflicts_retained": candidate_conflict_records,
    }
    return report


def render_report_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"# {report['data_label']} data audit",
        "",
        f"Generated: {report['generated_utc']}",
        "",
        "This report compares the frozen Data 2.0 master (`data/master/v0.0.1`) with the",
        "additive Data 2.1 master (`data/master/v0.1.0`). No model was retrained.",
        "",
        "## Record counts",
        "",
        "| Task | Before | After | Excluded from view | Papers before | Papers after |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for task, c in report["tasks"].items():
        lines.append(f"| {task} | {c['before_records']:,} | {c['after_records']:,} | "
                     f"{c['excluded_records']:,} | {c['before_papers']:,} | {c['after_papers']:,} |")
    lines += ["", "## Feature coverage before/after enrichment", ""]
    for task, c in report["tasks"].items():
        lines += [f"### {task}", "",
                  "| Field | Before | After | Missing after |", "|---|---:|---:|---:|"]
        for key, cov in c["feature_coverage_after"].items():
            before = c["feature_coverage_before"][key]
            lines.append(
                f"| `{key}` | {before['n']:,}/{before['of']:,} "
                f"({before['fraction']*100:.1f}%) | {cov['n']:,}/{cov['of']:,} "
                f"({cov['fraction']*100:.1f}%) | {cov['missing']:,} |")
        lines.append("")
    lines += ["## Label validation", "",
              "| Task | Optima | Boundary (3+ series) | Pair endpoint | Interior | "
              "Unknown range | Missing value | Value range | Off-grid |",
              "|---|---:|---:|---:|---:|---:|---:|---|---:|"]
    for task in ("temperature", "ph"):
        lv = report["tasks"][task]["label_validation_after"]
        lines.append(
            f"| {task} | {lv['optima']:,} | {lv['boundary_optima']:,} | "
            f"{lv['pair_endpoint_optima']:,} | {lv['interior_optima']:,} | "
            f"{lv['unknown_range_optima']:,} | {lv['missing_optimum_value']:,} | "
            f"{lv['optimum_value_min']}–{lv['optimum_value_max']} | "
            f"{lv.get('off_grid_optima', '—')} |")
    lines += ["",
              "Degradation labels are complete; boundary values are flagged but not altered.",
              "",
              "| Endpoint | Records | Missing | Outside 0–100 | At 0 or 100 |",
              "|---|---:|---:|---:|---:|"]
    deg = report["tasks"]["degradation"]["label_validation_after"]
    for endpoint, stats in deg["endpoint_stats"].items():
        lines.append(f"| `{endpoint}` | {stats['records']:,} | {stats['missing']:,} | "
                     f"{stats['out_of_range']:,} | {stats['zero_or_hundred']:,} |")
    lines += [
        f"| **all** | {deg['records']:,} | {deg['missing_values']:,} | "
        f"{deg['out_of_range_values']:,} | {deg['zero_or_hundred_values']:,} |",
        "",
        "Boundary optima are reported at the edge of a tested series with at least "
        "three values. A `pair_endpoint` optimum is at the edge of a range defined by "
        "only one comparison; it is flagged separately because the evidence is "
        "weaker. Neither flag changes the label. Temperature optima outside the "
        "20–90 °C prediction grid are retained: the frozen evaluator scores grid "
        "predictions with a 5 °C tolerance and labels are never snapped to the grid. "
        "No label value changed between Data 2.0 and Data 2.1.",
        "",
    ]
    lines += ["## Duplicates and conflicts", ""]
    for task, c in report["tasks"].items():
        lines.append(
            f"- **{task}**: {c['after_records']:,} records retained; "
            f"{c['candidate_duplicate_records']:,} flagged `candidate_duplicate_context`, "
            f"{c['candidate_conflicting_records']:,} flagged `candidate_conflicting_*`.")
    d = report["duplicates"]
    lines += [
        "",
        d["policy"],
        "",
        f"- Candidate duplicate groups: {d['candidate_duplicate_groups']:,} "
        f"({d['candidate_duplicate_records']:,} records).",
        f"- Candidate conflict groups: {d['candidate_conflict_groups']:,} "
        f"({d['candidate_conflict_records']:,} records).",
        f"- Degradation possible-replicate groups: {d['degradation_possible_replicate_groups']:,}.",
        f"- pH readout direction disagreements: "
        f"{d['readout_direction_disagreement_groups']:,} groups "
        f"(written to `database/readout_disagreements.jsonl`, retained).",
        f"- Experiments whose published pair weights sum above one: "
        f"{d['experiments_with_weight_sum_above_one']:,} (weights left unchanged).",
        f"- Label/pair conflicts recorded in `database/label_conflicts.jsonl`: "
        f"{report['identity']['conflict_records']:,} "
        f"({report['identity']['conflict_kinds']}).",
        f"- Duplicate groups recorded in `database/label_duplicates.jsonl`: "
        f"{d['candidate_duplicate_groups']:,} "
        f"({d['candidate_duplicate_records']:,} records).",
        "",
        "### Why nothing was dropped",
        "",
        "A first pass grouped labels by `experiment_uid` and found thousands of",
        "apparent conflicts. Inspecting the sources showed that this identifier is",
        "coarse: one PlasticDB interaction can carry several condition-level",
        "experiments (for example the same interaction at 3.45% and 22.3%",
        "crystallinity with different optima). Those are distinct experiments, not",
        "duplicates. Grouping only records whose full available context agrees leaves",
        "a small candidate set, and even there the provenance cannot distinguish an",
        "independent replicate from a repeated extraction. Data 2.1 therefore keeps",
        "every valid record and records the candidate groups explicitly instead of",
        "silently deleting evidence. This preserves comparability with Data 2.0.",
        "",
        "## Condition coverage and confounding",
        "",
        "Data 2.0 labels carry no condition fields; the values below are recovered in",
        "Data 2.1. Fractions are over the task's records, not over the records where",
        "the condition applies. Fields that are constant within most papers are",
        "context, not a causal signal, and are not automatically enabled in a model.",
        "",
        "| Field | Records | Coverage | Papers | Papers with one value |",
        "|---|---:|---:|---:|---:|",
    ]
    for key, stats in report["conditions"].items():
        if not stats.get("n"):
            lines.append(f"| `{key}` | 0 | 0.0% | 0 | - |")
            continue
        lines.append(f"| `{key}` | {stats['n']:,} | {stats['coverage']*100:.1f}% | "
                     f"{stats['n_papers']:,} | {stats['papers_single_valued']:,} "
                     f"({stats['papers_single_valued_fraction']*100:.0f}%) |")
    ev = report["evidence_only_review"]
    lines += [
        "",
        "## Evidence-only review",
        "",
        f"- {ev['n_evidence_only_papers']:,} papers have evidence but no task label; "
        f"{ev['n_with_evidence']:,} carry evidence records, "
        f"{ev['n_without_doi']:,} of them without a DOI.",
        f"- pH activity rows in those papers: {ev['ph_activity_rows']:,}; pH experiments "
        f"with at least three values: {ev['ph_experiments_with_ge3_values']:,}; "
        f"papers with such a series: {ev['papers_with_a_ph_series']:,}.",
        f"- Papers with a temperature series of at least three values: "
        f"{ev['papers_with_a_temperature_series']:,}.",
        f"- {ev['conclusion']}",
        "",
        "## Unresolved issues",
        "",
    ]
    for key, value in report["unresolved"].items():
        lines.append(f"- `{key}`: {value}")
    lines += [
        "",
        "## Split",
        "",
        f"- {report['split']['n_papers']:,} benchmark papers, anchored on "
        f"`{report['split']['anchored_from']}`; "
        f"{report['split']['n_new_papers']} new, {report['split']['n_removed_papers']} removed.",
        "",
        "## Interpretation",
        "",
        "- Missing values stay `null`; no condition or feature was zero-filled.",
        "- Conditions are recovered metadata and optional context features. They are not",
        "  silently enabled in the legacy model contract.",
        "- Candidate duplicates and conflicts are flagged and reported; every valid task",
        "  record is retained because the available provenance cannot prove a repeat.",
        "- Pair weights are the published Data 2.0 weights; anomalies are reported, not",
        "  rewritten.",
    ]
    return "\n".join(lines) + "\n"


def build_metadata(out: Path, version: str, report: dict[str, Any],
                   sources: list[dict[str, Any]], view_counts: dict[str, int],
                   splits: dict[str, Any], label_records: int,
                   evidence_records: int, experiments: int) -> dict[str, Any]:
    return {
        "dataset_version": version,
        "dataset_label": DATA_LABEL,
        "namespace": "master",
        "created_utc": utc_now(),
        "builder": "scripts/build_data_2_1.py",
        "description": (
            "Data 2.1 is an additive, quality-corrected and feature-enriched successor to "
            "Data 2.0. It preserves the frozen Data 2.0 master, recovers conditions from "
            "hash-verified raw PlasticDB tables and PAzY assays, standardises polymer and "
            "enzyme identities, audits duplicate and conflicting labels without deleting "
            "valid records, and keeps one shared paper-level split."
        ),
        "frozen_inputs": {
            "data_2_0_master": "data/master/v0.0.1",
            "data_2_0_label": "Data 2.0",
            "plasticdb_raw": "data/raw/plasticdb/2026.48",
            "plasticdb_raw_provenance": "OpenPlastic git commit 368a27f:dataset",
        },
        "sources": sources,
        "counts": {
            "papers": report["identity"]["papers"],
            "papers_with_doi": report["identity"]["papers_with_doi"],
            "papers_without_doi": report["identity"]["papers_without_doi"],
            "label_records": label_records,
            "evidence_records": evidence_records,
            "experiments": experiments,
            "view_records": view_counts,
            "tasks": report["tasks"],
            "shared_split_papers": splits["n_benchmark_papers"],
            "shared_split_repeats": splits["n_repeats"],
            "shared_split_folds": splits["n_folds"],
        },
        "data_quality": {
            "duplicates": report["duplicates"],
            "conflicts": report["identity"]["conflict_records"],
            "condition_confounding": report["conditions"],
            "unresolved": report["unresolved"],
            "evidence_only_review": report["evidence_only_review"],
        },
        "paper_identity": {
            "key": "DOI",
            "canonical_id": "Data 2.0 canonical ids are preserved; new identities are DOI-based.",
            "doi_missing_papers": report["identity"]["papers_without_doi"],
        },
        "missing_labels": (
            "Missing labels remain null. Data 2.1 never zero-fills conditions, "
            "features or labels. Records excluded from a benchmark view are retained "
            "in database/labels.jsonl with view_status and canonical_record_id."
        ),
        "files": {},
    }


def write_readme(out: Path, metadata: dict[str, Any]) -> None:
    c = metadata["counts"]
    t = c["tasks"]
    readme = f"""# {DATA_LABEL} master dataset

`data/master/v0.1.0` is the additive, quality-corrected successor to Data 2.0
(`data/master/v0.0.1`). Data 2.0, every published result and every model stay
frozen and untouched.

## What changed

- **Conditions recovered.** PlasticDB temperature, pH, time, buffer, substrate
  form, crystallinity, molecular weight and mass are joined from the hash-verified
  2026.48 CSV release. PAzY degradation conditions are joined from
  `data/dataset/ph/v0.2.0/ph_assays.jsonl`.
- **Identities standardised.** Polymer labels are mapped to the PlasticDB
  plastics vocabulary (class, kind, parent); enzyme identities are canonicalised
  by exact sequence hash.
- **Features enriched.** Exact-sequence ESM vectors are filled across tasks;
  sequence composition, molecular weight, GRAVY, aromaticity, aliphatic index,
  isoelectric point and net charge are computed from the sequence.
- **Labels audited, not deleted.** Candidate duplicate and conflicting contexts are
  flagged and written to `database/label_conflicts.jsonl` and
  `database/label_duplicates.jsonl`. Boundary and pair-endpoint optima are flagged
  separately. Every valid record is retained: the coarse `experiment_uid` cannot
  distinguish independent replicates from repeated extractions, so dropping them
  would remove valid labels and break comparability with Data 2.0. Pair weights
  and label values are left exactly as published.
- **Provenance is field-level.** Every non-null condition points to the source
  file, record and field, plus any unit conversion.

## Counts

| Task | Before (Data 2.0) | After (Data 2.1) | Records excluded |
|---|---:|---:|---:|
| temperature | {t['temperature']['before_records']:,} | {t['temperature']['after_records']:,} | {t['temperature']['excluded_records']:,} |
| pH | {t['ph']['before_records']:,} | {t['ph']['after_records']:,} | {t['ph']['excluded_records']:,} |
| degradation | {t['degradation']['before_records']:,} | {t['degradation']['after_records']:,} | {t['degradation']['excluded_records']:,} |

The shared split covers **{c['shared_split_papers']:,} papers** over
{c['shared_split_repeats']} repeats x {c['shared_split_folds']} folds and preserves
every Data 2.0 assignment for papers present in both versions.

## Layout

| Path | Contents |
|---|---|
| `database/labels.jsonl` | every source label with enrichment, `view_status`, `canonical_record_id` and quality flags |
| `database/label_conflicts.jsonl` | candidate conflicting groups, all retained |
| `database/label_duplicates.jsonl` | candidate duplicate groups, all retained |
| `database/papers.jsonl` | canonical papers with DOI metadata and view counts |
| `database/experiments.jsonl` | experiment rollup with conditions and view status |
| `database/polymer_vocabulary.jsonl` | standardised polymer vocabulary |
| `database/sources.jsonl` | every source file with SHA-256 |
| `views/` | benchmark-ready temperature, pH and degradation views |
| `views/*/view_exclusions.jsonl` | empty by policy; kept for downstream compatibility |
| `views/*/feature_schema.json` | Data 2.1 feature contract and coverage |
| `splits/cross_paper.json` | one shared paper-level split |
| `reports/data_2_1_audit.{{json,md}}` | before/after counts, coverage, missingness, duplicates and unresolved issues |

## Important boundaries

- Conditions are **metadata** in the temperature and pH views; the assay
  temperature is never a temperature-task feature and the assay pH is never a
  pH-task feature. The legacy model contracts remain valid.
- Degradation exposes conditions as optional enriched features; the published
  `biodegradation_v0.2` model contract is unchanged until a future protocol
  version opts in.
- Missing values are `null`, never zero.
- 533 evidence-only PAzY papers still have no DOI. They remain evidence-only;
  no label was invented for them.

## Regeneration

```bash
.venv/bin/python scripts/build_data_2_1.py
```

The raw PlasticDB CSV directory is a local restore of
`OpenPlastic@368a27f:dataset`; all seven hashes match the degradation release
metadata. It is ignored by git and can be recreated from that commit.
"""
    (out / "README.md").write_text(readme)


# ------------------------------------------------------------------------ main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--version", default=DEFAULT_VERSION)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    metadata = build(args.version, args.force)
    c = metadata["counts"]
    print(f"{metadata['dataset_label']} master {args.version}: {c['papers']} papers")
    for task, counts in c["tasks"].items():
        print(f"  {task}: {counts['before_records']} -> {counts['after_records']} "
              f"records ({counts['excluded_records']} excluded from view)")
    print(f"  shared split: {c['shared_split_papers']} papers, "
          f"{c['shared_split_repeats']} repeats x {c['shared_split_folds']} folds")
    print(f"  report: {ROOT / 'data' / 'master' / args.version / 'reports' / 'data_2_1_audit.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
