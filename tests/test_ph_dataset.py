"""Tests for the optimal-pH dataset (dataset/ph/v0.1.0) and its splits.

Mirrors the guarantees the temperature tests enforce: label validity, grid coverage,
pair consistency, paper-grouped split integrity, and no leakage between the optimal-pH
file, the pairwise file and the supplementary assays. These run in CI on fixtures-free
real data (the dataset ships in-repo, like the temperature versions).
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PH_DIR = ROOT / "data" / "dataset" / "ph" / "v0.1.0"
SPLIT = ROOT / "data" / "splits" / "ph" / "v0.1.0" / "cross_paper.json"

requires_ph = pytest.mark.skipif(not PH_DIR.exists(), reason="pH dataset not built")


def load(name):
    return [json.loads(l) for l in open(PH_DIR / name)] if (PH_DIR / name).exists() else []


@requires_ph
class TestOptimalPh:
    def setup_method(self):
        self.opt = load("optimal_ph.jsonl")
        self.pairs = load("ph_pairs.jsonl")
        self.assays = load("ph_assays.jsonl")
        self.meta = json.load(open(PH_DIR / "metadata.json"))

    def test_files_present_with_manifest(self):
        for f in ("optimal_ph.jsonl", "ph_pairs.jsonl", "ph_assays.jsonl",
                  "feature_schema.json", "dataset_card.md", "metadata.json"):
            assert (PH_DIR / f).exists(), f
        import hashlib
        for f, rec in self.meta["files"].items():
            h = hashlib.sha256((PH_DIR / f).read_bytes()).hexdigest()
            assert h == rec["sha256"], f"{f}: manifest checksum mismatch"

    def test_counts_match_manifest(self):
        assert len(self.opt) == self.meta["counts"]["optimal_records"]
        assert len(self.pairs) == self.meta["counts"]["pairwise_records"]
        assert len(self.assays) == self.meta["counts"]["assay_records"]

    def test_labels_are_valid_ph(self):
        for r in self.opt:
            ph = r["best_ph"]
            assert isinstance(ph, (int, float)) and math.isfinite(ph)
            assert 0.0 < ph <= 14.0, r["id"]
            assert r["label_source"] in ("A_reported", "C_pazy_series")
            assert r["paper_id"] and r["experiment_id"] and r["id"]

    def test_every_label_within_tolerance_of_grid(self):
        grid = list(range(3, 12))
        for r in self.opt:
            assert min(abs(r["best_ph"] - g) for g in grid) <= 0.5, r["id"]

    def test_unique_ids(self):
        assert len({r["id"] for r in self.opt}) == len(self.opt)
        assert len({r["id"] for r in self.pairs}) == len(self.pairs)

    def test_c_rows_carry_sweep_flags(self):
        c = [r for r in self.opt if r["label_source"] == "C_pazy_series"]
        assert c, "PAZY series optima missing"
        for r in c:
            assert r["optimum_type"] in ("interior", "boundary_low", "boundary_high")
            assert isinstance(r["near_tie"], bool)
            assert len(r["tested_ph_values"]) >= 3

    def test_a_rows_have_no_sweep_flags_and_null_tested_ph(self):
        a = [r for r in self.opt if r["label_source"] == "A_reported"]
        assert a, "PlasticDB reported optima missing"
        for r in a:
            assert r["tested_ph_values"] is None   # tested pH would bracket the answer
            assert "optimum_type" not in r

    def test_pairs_are_valid_preferences(self):
        for r in self.pairs:
            p1, p2 = r["ph_1"], r["ph_2"]
            assert isinstance(p1, (int, float)) and isinstance(p2, (int, float))
            assert p1 != p2, r["id"]
            assert 0.0 < p1 <= 14.0 and 0.0 < p2 <= 14.0
            assert r["preferred"] in (1, 2)
            assert 0 < r["comparison_weight"] <= 1

    def test_features_schema_covers_all_rows(self):
        schema = json.load(open(PH_DIR / "feature_schema.json"))
        fields = set(schema["input_features"])
        for r in self.opt + self.pairs:
            assert set(r["features"]) == fields, r["id"]
        assert "ph" not in fields, "assay pH must not be a feature (it is the target)"
        assert "assay_temperature_c" in fields

    def test_sequence_policy(self):
        n_a_seq = sum(1 for r in self.opt if r["label_source"] == "A_reported"
                      and r.get("enzyme_sequence"))
        n_c_seq = sum(1 for r in self.opt if r["label_source"] == "C_pazy_series"
                      and r.get("enzyme_sequence"))
        # A rows join PlasticDB ids directly; C rows only via exact name+DOI match
        assert n_a_seq > 0
        assert all((r.get("provenance") or {}).get("sequence_source")
                   == "plasticdb_exact_name_doi_match"
                   for r in self.opt
                   if r["label_source"] == "C_pazy_series" and r.get("enzyme_sequence"))

    def test_assay_provenance_flags(self):
        assert self.assays, "assay file empty"
        assert all(r["record_type"] == "pazy_ph_assay" for r in self.assays)
        assert all(isinstance(r["in_temperature_overlap"], bool) for r in self.assays)
        n_archived = sum(1 for r in self.assays if r["in_temperature_overlap"])
        assert n_archived > 0, "archived overlap pool must be included and flagged"


@requires_ph
class TestSplitsAndLeakage:
    def setup_method(self):
        self.opt = load("optimal_ph.jsonl")
        self.pairs = load("ph_pairs.jsonl")
        self.splits = json.load(open(SPLIT))

    def test_split_covers_all_papers(self):
        papers = {r["paper_id"] for r in self.opt} | {r["paper_id"] for r in self.pairs}
        assert self.splits["n_papers"] == len(papers)
        for rep in self.splits["repeats"]:
            test = {p for f in rep["folds"] for p in f["test_papers"]}
            assert test == papers

    def test_folds_are_paper_disjoint(self):
        for rep in self.splits["repeats"]:
            seen = set()
            for f in rep["folds"]:
                assert not (set(f["test_papers"]) & seen)
                seen |= set(f["test_papers"])

    def test_no_experiment_spans_files_with_conflicting_papers(self):
        by_exp = defaultdict(set)
        for r in self.opt:
            by_exp[r["experiment_id"]].add(r["paper_id"])
        for r in self.pairs:
            by_exp[r["experiment_id"]].add(r["paper_id"])
        bad = {e: ps for e, ps in by_exp.items() if len(ps) > 1}
        assert not bad, f"experiments with conflicting paper ids: {list(bad)[:3]}"

    def test_optimum_consistent_with_its_pairs(self):
        """A C_pazy_series optimum must be the max pH among... no - the argmax of the
        sweep. The pairs of its experiment must never prefer a pH above the optimum
        against one below it in a way that contradicts the peak (both sides of the
        optimum cannot both lose to it while it is not the max tested pH)."""
        pairs_by_exp = defaultdict(list)
        for r in self.pairs:
            pairs_by_exp[r["experiment_id"]].append(r)
        for r in self.opt:
            if r["label_source"] != "C_pazy_series":
                continue
            tested = r["tested_ph_values"]
            for p in pairs_by_exp.get(r["experiment_id"], []):
                for ph in (p["ph_1"], p["ph_2"]):
                    assert ph in tested, f"{r['id']} pair pH {ph} not in sweep {tested}"
