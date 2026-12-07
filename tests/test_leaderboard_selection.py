"""Current boards keep the previous lineup plus three requested regressors."""
from scripts.leaderboard_selection import select_entries


def rows(ids):
    return [{"submission_id": name, "submission_name": name, "openplastic_score": 42.0}
            for name in ids]


def test_temperature_lineup_and_previous_display_name():
    keep = ["openplastic_coverage_ensemble_v1_0_1", "openplastic_reg_kernel",
            "baseline_plastic_only", "enzyme_only_ridge",
            "enzyme_only_gradient_boosting", "enzyme_only_mlp"]
    extras = ["enzyme_only", "openplastic_coverage_ensemble_inner4",
              "openplastic_coverage_ensemble_pazy_inner4", "openplastic_coverage_ensemble",
              "openplastic_coverage_ensemble_pazy", "openplastic_coverage_ensemble_v2"]
    original = rows(keep + extras)
    selected = select_entries(original, "temperature", "v1.0.1")
    assert [r["submission_id"] for r in selected] == keep
    assert selected[0]["submission_name"] == "OpenPlastic-CoverageEnsemble"
    assert original[0]["submission_name"] == keep[0]  # no result mutation
    assert all(r["openplastic_score"] == 42.0 for r in selected)


def test_ph_keeps_original_four_plus_requested_three():
    keep = ["ph_pairs_ensemble", "ph_reg_kernel", "ph_rlat", "ph_baseline_prior",
            "ph_enzyme_only_ridge", "ph_enzyme_only_gradient_boosting", "ph_enzyme_only_mlp"]
    selected = select_entries(rows(keep + ["ph_enzyme_only"]), "optimal_ph", "v0.4.0")
    assert [r["submission_id"] for r in selected] == keep


def test_archives_are_not_filtered():
    original = rows(["historical_model"])
    for task,version in [("temperature", "v0.0.1"), ("temperature", "v1.0"),
                         ("optimal_ph", "v0.1.0"), ("optimal_ph", "v0.2.0"),
                         ("optimal_ph", "v0.3.0")]:
        assert select_entries(original, task, version) is original
