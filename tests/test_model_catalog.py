"""Canonical model catalog: active rosters, aliases and reusable descriptions."""
from __future__ import annotations

import json
from pathlib import Path

from scripts import model_catalog as C

ROOT = Path(__file__).resolve().parents[1]

SIX = [
    "baseline_plastic_only",
    "identity_polymer_baseline",
    "enzyme_prior",
    "openplastic_reg_kernel",
    "seqpoly_duo",
    "openplastic_coverage_ensemble",
]
NAMES = [
    "Polymer Prior",
    "Enzyme–Polymer Lookup",
    "Enzyme Prior",
    "LightGBM–Residual Kernel",
    "LightGBM–Pairwise Ensemble",
    "LightGBM–Multi-Strategy Ensemble",
]

THREE = ["enzyme_prior", "ridge_regression", "openplastic_reg_kernel"]
THREE_NAMES = ["Enzyme Prior", "Ridge Regression", "LightGBM"]


def test_temperature_roster_is_the_three_active_models():
    archived_five = ["baseline_plastic_only", "identity_polymer_baseline",
                     "openplastic_reg_kernel", "seqpoly_duo",
                     "openplastic_coverage_ensemble"]
    assert C.active_ids("temperature") == THREE
    assert C.active_ids("temperature", "v0.0.14") == THREE
    # v0.0.13 and older are history; their six-model rosters must never change.
    assert C.active_ids("temperature", "v0.0.13") == SIX
    assert C.active_ids("temperature", "v0.0.11") == archived_five
    assert C.active_ids("temperature", "v1.0.1") == [
        "openplastic_coverage_ensemble_v1_0_1", "openplastic_reg_kernel",
        "seqpoly_duo", "enzyme_only_mlp", "enzyme_only_gradient_boosting",
        "enzyme_only_ridge", "baseline_plastic_only"]
    assert [C.display_name(model_id) for model_id in SIX] == NAMES
    assert [C.version_display_name(model_id, "temperature", "v0.0.14")
            for model_id in THREE] == THREE_NAMES


def test_historical_display_names_still_resolve():
    assert C.resolve("Baseline-PlasticOnly") == "baseline_plastic_only"
    assert C.resolve("OpenPlastic-RegKernel") == "openplastic_reg_kernel"
    assert C.resolve("SeqPoly-Duo") == "seqpoly_duo"
    assert C.resolve("OpenPlastic-CoverageEnsemble") == "openplastic_coverage_ensemble"
    assert C.resolve("Enzyme–Polymer Lookup") == "identity_polymer_baseline"
    assert C.resolve("unknown-model") == "unknown-model"


def test_excluded_variants_are_preserved_but_not_active():
    excluded = set(C.excluded_ids("temperature"))
    for model_id in ["enzyme_only", "enzyme_only_ridge",
                     "enzyme_only_gradient_boosting", "enzyme_only_mlp",
                     "openplastic_coverage_ensemble_v1_0_1",
                     "openplastic_coverage_ensemble_inner4",
                     "openplastic_coverage_ensemble_pazy",
                     "openplastic_coverage_ensemble_pazy_inner4",
                     "openplastic_coverage_ensemble_v2"]:
        assert model_id in excluded
        assert model_id not in SIX
        assert (ROOT / "src" / "models" / model_id / "model.py").is_file()
    placeholder = C.entry("structure_aware_pazy_ensemble")
    assert placeholder["status"] == "placeholder"
    # Git cannot store empty directories, so the placeholder exists only in a
    # developer checkout. The catalog entry, not the filesystem, is authoritative.
    assert placeholder["implementation"] == "src/models/structure_aware_pazy_ensemble/"


def test_each_canonical_model_has_display_metadata():
    for model_id in SIX:
        meta = json.loads(
            (ROOT / "src" / "models" / model_id / "metadata.json").read_text())
        for field in ("display_name", "architecture", "inputs", "prediction",
                      "description"):
            assert meta.get(field), (model_id, field)
        catalog = C.entry(model_id)
        assert catalog["display_name"] == meta["display_name"]
        assert catalog["architecture"] == meta["architecture"]


PH_SIX = [
    "ph_baseline_prior",
    "identity_polymer_baseline",
    "enzyme_prior",
    "ph_reg_kernel",
    "ph_seqpoly_duo",
    "ph_rlat",
]
PH_NAMES = [
    "Polymer Median Prior",
    "Enzyme–Polymer Lookup",
    "Enzyme Prior",
    "LightGBM–Residual Kernel (pH)",
    "LightGBM–Sequence–Polymer Ensemble (pH)",
    "LightAttention–Residual Network",
]
PH_THREE = ["enzyme_prior", "ridge_regression", "ph_reg_kernel"]


def test_ph_roster_is_the_three_active_models():
    archived_five = ["ph_baseline_prior", "identity_polymer_baseline",
                     "ph_reg_kernel", "ph_seqpoly_duo", "ph_rlat"]
    assert C.active_ids("optimal_ph") == PH_THREE
    assert C.active_ids("optimal_ph", "v0.0.14") == PH_THREE
    # v0.0.13 keeps its six-model roster.
    assert C.active_ids("optimal_ph", "v0.0.13") == PH_SIX
    assert C.active_ids("optimal_ph", "v0.0.11") == archived_five
    assert [C.display_name(model_id, task="optimal_ph") for model_id in PH_SIX] == PH_NAMES
    assert [C.version_display_name(model_id, "optimal_ph", "v0.0.14")
            for model_id in PH_THREE] == ["Enzyme Prior", "Ridge Regression",
                                          "LightGBM"]


def test_ph_redundant_configurations_are_excluded_but_preserved():
    excluded = set(C.excluded_ids("optimal_ph"))
    for model_id in ["ph_enzyme_only", "ph_enzyme_only_ridge",
                     "ph_enzyme_only_gradient_boosting", "ph_enzyme_only_mlp",
                     "ph_pairs_ensemble"]:
        assert model_id in excluded
        assert model_id not in PH_SIX
        assert (ROOT / "src" / "models" / model_id / "model.py").is_file()
        assert C.entry(model_id)["status"] == "excluded"
    # The published v0.4.0/v0.5.0 boards keep the EnzymeOnly configurations they listed.
    published = set(C.active_ids("optimal_ph", "v0.5.0"))
    for model_id in ["ph_enzyme_only_ridge", "ph_enzyme_only_gradient_boosting",
                     "ph_enzyme_only_mlp"]:
        assert model_id in published


def test_each_canonical_ph_model_has_display_metadata_and_limitations():
    for model_id in PH_SIX:
        meta = json.loads(
            (ROOT / "src" / "models" / model_id / "metadata.json").read_text())
        for field in ("display_name", "architecture", "inputs", "prediction",
                      "limitations"):
            assert meta.get(field), (model_id, field)
        catalog = C.entry(model_id, task="optimal_ph")
        assert catalog["display_name"] == meta["display_name"]
        assert catalog["limitations"] and meta["limitations"]
        if model_id != "identity_polymer_baseline":   # shared across tasks
            assert catalog["limitations"] == meta["limitations"]


def test_ph_and_degradation_models_use_the_same_description_mechanism():
    assert C.display_name("ph_seqpoly_duo", task="optimal_ph") == \
        "LightGBM–Sequence–Polymer Ensemble (pH)"
    assert C.display_name("ph_reg_kernel", task="optimal_ph") == \
        "LightGBM–Residual Kernel (pH)"
    # Historical names remain resolvable aliases after the rename.
    assert C.resolve("pH-SeqPoly-Duo") == "ph_seqpoly_duo"
    assert C.resolve("pH-RegKernel") == "ph_reg_kernel"
    assert C.resolve("OpenPlastic-RLAT") == "ph_rlat"
    assert C.display_name("biodegradation_seqpoly",
                          task="degradation") == \
        "Ridge–Forest–Boosting Ensemble (degradation)"
    assert C.display_name("biodegradation_baseline_polymer_only",
                          task="degradation") == \
        "Polymer Median Prior (degradation)"
    assert C.resolve("Biodegradation-SeqPoly") == "biodegradation_seqpoly"
    assert C.resolve("Baseline-PolymerOnly") == "biodegradation_baseline_polymer_only"
    # The shared lookup model has task-specific prediction text.
    temperature = C.entry("identity_polymer_baseline", task="temperature")
    ph = C.entry("identity_polymer_baseline", task="optimal_ph")
    degradation = C.entry("identity_polymer_baseline", task="degradation")
    assert temperature["prediction"] != degradation["prediction"]
    assert ph["prediction"] != temperature["prediction"]
    assert "endpoint" in degradation["prediction"].lower()


DEGRADATION = [
    "biodegradation_baseline_polymer_only",
    "identity_polymer_baseline",
    "enzyme_prior",
    "biodegradation_seqpoly",
    "biodegradation_reg_kernel",
    "biodegradation_seqpoly_duo",
]
DEGRADATION_NAMES = [
    "Polymer Median Prior (degradation)",
    "Enzyme–Polymer Lookup",
    "Enzyme Prior",
    "Ridge–Forest–Boosting Ensemble (degradation)",
    "LightGBM–Residual Kernel (degradation)",
    "LightGBM–Sequence–Polymer Ensemble (degradation)",
]
DEGRADATION_THREE = ["enzyme_prior", "ridge_regression",
                     "biodegradation_reg_kernel"]


def test_degradation_roster_is_endpoint_aware_and_versioned():
    archived_five = ["biodegradation_baseline_polymer_only",
                     "identity_polymer_baseline", "biodegradation_seqpoly",
                     "biodegradation_reg_kernel", "biodegradation_seqpoly_duo"]
    assert C.active_ids("degradation") == DEGRADATION_THREE
    assert C.active_ids("degradation", "v0.0.14") == DEGRADATION_THREE
    # v0.0.13 keeps its six-endpoint-aware roster.
    assert C.active_ids("degradation", "v0.0.13") == DEGRADATION
    assert C.active_ids("degradation", "v0.2.0") == archived_five
    assert C.active_ids("degradation", "v0.0.11") == [
        "biodegradation_baseline_polymer_only", "biodegradation_seqpoly",
        "identity_polymer_baseline"]
    assert C.active_ids("degradation", "v0.1.0") == [
        "biodegradation_baseline_polymer_only", "biodegradation_seqpoly"]
    assert [C.display_name(model_id, task="degradation")
            for model_id in DEGRADATION] == DEGRADATION_NAMES
    assert C.version_display_name("biodegradation_seqpoly", "degradation",
                                  "v0.1.0") == "Biodegradation-SeqPoly"
    assert C.version_display_name("biodegradation_baseline_polymer_only",
                                  "degradation", "v0.1.0") == \
        "Baseline-PolymerOnly"
    assert C.version_display_name("biodegradation_seqpoly", "degradation",
                                  "v0.0.11") is None
    assert C.version_display_name("biodegradation_reg_kernel", "degradation",
                                  "v0.2.0") is None


def test_each_canonical_degradation_model_has_display_metadata():
    for model_id in DEGRADATION:
        meta = json.loads(
            (ROOT / "src" / "models" / model_id / "metadata.json").read_text())
        for field in ("display_name", "architecture", "inputs", "prediction",
                      "description", "limitations"):
            assert meta.get(field), (model_id, field)
        catalog = C.entry(model_id, task="degradation")
        assert catalog["display_name"] == meta["display_name"]
        assert catalog["architecture"] == meta["architecture"]


def test_catalog_has_no_duplicate_aliases():
    seen = {}
    for canonical_id, entry in C.load_catalog()["models"].items():
        for value in [canonical_id, entry.get("canonical_id"),
                      entry.get("display_name"), *(entry.get("aliases") or [])]:
            if not value:
                continue
            key = value.casefold()
            assert key not in seen or seen[key] == canonical_id, (value, seen.get(key))
            seen[key] = canonical_id


def test_archived_boards_keep_their_published_display_names():
    # The current display name applies to the active board; published archives keep the
    # names they were scored under.
    assert C.version_display_name("ph_seqpoly_duo", "optimal_ph", "v0.5.0") == \
        "pH-SeqPoly-Duo"
    assert C.version_display_name("ph_rlat", "optimal_ph", "v0.4.0") == \
        "OpenPlastic-RLAT"
    assert C.version_display_name("ph_rlat", "optimal_ph", "v0.0.1") is None
    assert C.version_display_name("openplastic_reg_kernel", "temperature",
                                  "v1.0.1") == "OpenPlastic-RegKernel"
    assert C.version_display_name("openplastic_reg_kernel", "temperature",
                                  "v0.0.11") is None
    assert C.version_display_name("ph_rlat", "optimal_ph", "v0.1.0") is None
    assert C.version_display_name("biodegradation_seqpoly", "degradation",
                                  "v0.1.0") == "Biodegradation-SeqPoly"
    assert C.version_display_name("biodegradation_baseline_polymer_only",
                                  "degradation", "v0.1.0") == \
        "Baseline-PolymerOnly"


def test_active_evaluators_select_the_results_version_roster():
    from scripts import evaluate_unified, evaluate_unified_ph
    from scripts import evaluate_unified_degradation

    assert evaluate_unified.RESULTS_VERSION == "v0.0.14"
    assert evaluate_unified_ph.RESULTS_VERSION == "v0.0.14"
    assert evaluate_unified_degradation.RESULTS_VERSION == "v0.0.14"
    assert evaluate_unified.CATALOG.active_ids(
        "temperature", evaluate_unified.RESULTS_VERSION) == THREE
    assert evaluate_unified_ph.CATALOG.active_ids(
        "optimal_ph", evaluate_unified_ph.RESULTS_VERSION) == PH_THREE
    assert evaluate_unified_degradation.CATALOG.active_ids(
        "degradation", evaluate_unified_degradation.RESULTS_VERSION) == \
        DEGRADATION_THREE
