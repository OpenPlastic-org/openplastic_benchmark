"""The active v0.0.14 boards are three models; archives keep their published rosters."""
from scripts.leaderboard_selection import select_entries


def rows(ids):
    return [{"submission_id": name, "submission_name": name, "openplastic_score": 42.0}
            for name in ids]


def test_temperature_active_board_is_the_three_models():
    keep = ["enzyme_prior", "ridge_regression", "openplastic_reg_kernel"]
    extras = ["baseline_plastic_only", "identity_polymer_baseline", "seqpoly_duo",
              "openplastic_coverage_ensemble", "enzyme_only_ridge"]
    selected = select_entries(rows(keep + extras), "temperature", "v0.0.14")
    assert [r["submission_id"] for r in selected] == keep
    assert [r["submission_name"] for r in selected] == [
        "Enzyme Prior", "Ridge Regression", "LightGBM"]


def test_ph_active_board_is_the_three_models():
    keep = ["enzyme_prior", "ridge_regression", "ph_reg_kernel"]
    extras = ["ph_baseline_prior", "identity_polymer_baseline", "ph_seqpoly_duo",
              "ph_rlat"]
    selected = select_entries(rows(keep + extras), "optimal_ph", "v0.0.14")
    assert [r["submission_id"] for r in selected] == keep
    assert [r["submission_name"] for r in selected] == [
        "Enzyme Prior", "Ridge Regression", "LightGBM"]


def test_degradation_active_board_is_the_three_models():
    keep = ["enzyme_prior", "ridge_regression", "biodegradation_reg_kernel"]
    extras = ["biodegradation_baseline_polymer_only", "identity_polymer_baseline",
              "biodegradation_seqpoly", "biodegradation_seqpoly_duo"]
    selected = select_entries(rows(keep + extras), "degradation", "v0.0.14")
    assert [r["submission_id"] for r in selected] == keep
    assert [r["submission_name"] for r in selected] == [
        "Enzyme Prior", "Ridge Regression", "LightGBM"]


def test_temperature_roster_is_exactly_the_six_canonical_models():
    keep = ["baseline_plastic_only", "identity_polymer_baseline", "enzyme_prior",
            "openplastic_reg_kernel", "seqpoly_duo",
            "openplastic_coverage_ensemble"]
    extras = ["enzyme_only", "enzyme_only_ridge",
              "enzyme_only_gradient_boosting", "enzyme_only_mlp",
              "openplastic_coverage_ensemble_v1_0_1",
              "openplastic_coverage_ensemble_inner4",
              "openplastic_coverage_ensemble_pazy_inner4",
              "openplastic_coverage_ensemble_pazy",
              "openplastic_coverage_ensemble_v2"]
    original = rows(keep + extras)
    selected = select_entries(original, "temperature", "v0.0.13")
    assert [r["submission_id"] for r in selected] == keep
    assert [r["submission_name"] for r in selected] == [
        "Polymer Prior", "Enzyme–Polymer Lookup", "Enzyme Prior",
        "LightGBM–Residual Kernel", "LightGBM–Pairwise Ensemble",
        "LightGBM–Multi-Strategy Ensemble"]
    assert original[0]["submission_name"] == "baseline_plastic_only"  # no mutation
    assert all(r["openplastic_score"] == 42.0 for r in selected)


def test_temperature_unified_board_uses_the_same_roster():
    keep = ["baseline_plastic_only", "identity_polymer_baseline", "enzyme_prior",
            "openplastic_reg_kernel", "seqpoly_duo",
            "openplastic_coverage_ensemble"]
    selected = select_entries(rows(keep + ["enzyme_only"]), "temperature", "v0.0.13")
    assert [r["submission_id"] for r in selected] == keep


def test_ph_keeps_its_published_lineup():
    keep = ["ph_pairs_ensemble", "ph_reg_kernel", "ph_rlat", "ph_baseline_prior",
            "ph_enzyme_only_ridge", "ph_enzyme_only_gradient_boosting",
            "ph_enzyme_only_mlp"]
    selected = select_entries(rows(keep + ["ph_enzyme_only"]), "optimal_ph", "v0.4.0")
    assert [r["submission_id"] for r in selected] == keep
    # Archived boards keep their published display names.
    names = {r["submission_id"]: r["submission_name"] for r in selected}
    assert names["ph_pairs_ensemble"] == "pH-PairsEnsemble"
    assert names["ph_reg_kernel"] == "pH-RegKernel"
    assert names["ph_rlat"] == "OpenPlastic-RLAT"
    assert names["ph_baseline_prior"] == "pH-Baseline-Prior"


def test_ph_unified_board_is_the_six_canonical_models():
    keep = ["ph_baseline_prior", "identity_polymer_baseline", "enzyme_prior",
            "ph_reg_kernel", "ph_seqpoly_duo", "ph_rlat"]
    extras = ["ph_pairs_ensemble", "ph_enzyme_only", "ph_enzyme_only_ridge",
              "ph_enzyme_only_gradient_boosting", "ph_enzyme_only_mlp"]
    selected = select_entries(rows(keep + extras), "optimal_ph", "v0.0.13")
    assert [r["submission_id"] for r in selected] == keep
    assert [r["submission_name"] for r in selected] == [
        "Polymer Median Prior", "Enzyme–Polymer Lookup", "Enzyme Prior",
        "LightGBM–Residual Kernel (pH)",
        "LightGBM–Sequence–Polymer Ensemble (pH)",
        "LightAttention–Residual Network"]


def test_ph_archived_boards_keep_original_names_after_the_rename():
    keep = ["ph_seqpoly_duo", "ph_reg_kernel", "ph_rlat", "ph_baseline_prior",
            "ph_pairs_ensemble"]
    selected = select_entries(rows(keep), "optimal_ph", "v0.5.0")
    names = {r["submission_id"]: r["submission_name"] for r in selected}
    assert names["ph_seqpoly_duo"] == "pH-SeqPoly-Duo"
    assert names["ph_reg_kernel"] == "pH-RegKernel"
    assert names["ph_rlat"] == "OpenPlastic-RLAT"
    assert names["ph_baseline_prior"] == "pH-Baseline-Prior"


def test_historical_archives_are_not_filtered():
    original = rows(["historical_model"])
    # Only explicitly curated boards are filtered; an unknown/uncurated version keeps
    # every row it was published with.
    for task, version in [("temperature", "v9.9.9"),
                          ("optimal_ph", "v9.9.9")]:
        assert select_entries(original, task, version) is original


def test_degradation_index_board_uses_the_six_endpoint_aware_models():
    keep = ["biodegradation_baseline_polymer_only", "identity_polymer_baseline",
            "enzyme_prior", "biodegradation_seqpoly",
            "biodegradation_reg_kernel", "biodegradation_seqpoly_duo"]
    selected = select_entries(rows(keep + ["biodegradation_old_variant"]),
                              "degradation", "v0.0.13")
    assert [r["submission_id"] for r in selected] == keep
    assert [r["submission_name"] for r in selected] == [
        "Polymer Median Prior (degradation)", "Enzyme–Polymer Lookup",
        "Enzyme Prior",
        "Ridge–Forest–Boosting Ensemble (degradation)",
        "LightGBM–Residual Kernel (degradation)",
        "LightGBM–Sequence–Polymer Ensemble (degradation)"]


def test_archived_v0_0_11_boards_keep_their_five_models():
    keep = ["baseline_plastic_only", "identity_polymer_baseline",
            "openplastic_reg_kernel", "seqpoly_duo",
            "openplastic_coverage_ensemble"]
    selected = select_entries(rows(keep + ["enzyme_prior"]), "temperature",
                              "v0.0.11")
    assert [r["submission_id"] for r in selected] == keep
