"""Enzyme Prior uses enzyme identity only and falls back to the global fold prior."""
from __future__ import annotations

import json
from pathlib import Path

from src.models.enzyme_prior import model as M

ROOT = Path(__file__).resolve().parents[1]


def _rows(task, values):
    return [{"paper_id": f"p{i}", "id": str(i), **row}
            for i, row in enumerate(values)]


def test_temperature_ignores_polymer_and_uses_the_enzyme_table():
    rows = _rows("temperature", [
        {"enzyme_id": "e1", "polymer": "PET", "best_temperature": 40.0},
        {"enzyme_id": "e1", "polymer": "PE", "best_temperature": 40.0},
        {"enzyme_id": "e2", "polymer": "PET", "best_temperature": 70.0},
    ])
    fitted = M.train(rows, [])
    first = M.predict(fitted, {"enzyme_id": "e1", "polymer": "PET"})
    second = M.predict(fitted, {"enzyme_id": "e1", "polymer": "PU"})
    assert first == second
    assert set(first) <= set(M.TEMPERATURE_GRID)
    assert len(set(first)) == 3
    assert first[0] == 40.0


def test_unseen_enzyme_and_missing_identity_use_the_global_prior():
    rows = _rows("temperature", [
        {"enzyme_id": "e1", "best_temperature": 40.0},
        {"enzyme_id": "e2", "best_temperature": 40.0},
        {"enzyme_id": "e2", "best_temperature": 70.0},
        {"best_temperature": 40.0},
    ])
    fitted = M.train(rows, [])
    unseen = M.predict(fitted, {"enzyme_id": "never-seen"})
    missing = M.predict(fitted, {"polymer": "PET"})
    assert unseen == missing
    assert unseen[0] == 40.0
    assert fitted["missing_identity"] == "global_prior"


def test_ph_and_each_degradation_endpoint_fall_back_separately():
    ph = M.train(_rows("ph", [
        {"enzyme_id": "e1", "best_ph": 6.0},
        {"enzyme_id": "e2", "best_ph": 8.0},
    ]), [])
    assert M.predict(ph, {"enzyme_id": "unseen"}) == 7.0

    degradation = M.train(_rows("degradation", [
        {"enzyme_id": "e1", "endpoint": "mass_loss_percent",
         "degradation_percent": 20.0},
        {"enzyme_id": "e2", "endpoint": "mass_loss_percent",
         "degradation_percent": 40.0},
        {"enzyme_id": "e1", "endpoint": "depolymerization_percent",
         "degradation_percent": 10.0},
        {"enzyme_id": "e1", "endpoint": "conversion_percent",
         "degradation_percent": 5.0},
    ]), [])
    sample = {"enzyme_id": "unseen"}
    assert M.predict(degradation, sample, "mass_loss_percent") == 30.0
    assert M.predict(degradation, sample, "depolymerization_percent") == 10.0
    assert M.predict(degradation, sample, "conversion_percent") == 5.0
    # Endpoint labels are never pooled: e1 has no depolymerization label, so its
    # depolymerization prediction uses that endpoint's global prior, not mass loss.
    assert M.predict(degradation, {"enzyme_id": "e1"},
                     "depolymerization_percent") == 10.0


def test_sequence_digest_is_a_stable_identity_when_no_enzyme_id_exists():
    sequence = "ACDEFGHIKLMNPQRSTVWY"
    fitted = M.train(_rows("ph", [
        {"enzyme_sequence": sequence, "best_ph": 5.5},
        {"enzyme_sequence": "YYYY", "best_ph": 9.0},
    ]), [])
    assert M.predict(fitted, {"enzyme_sequence": f"  {sequence}  "}) == 5.5
    assert M.predict(fitted, {"enzyme_sequence": "ACDE"}) == 7.25
    assert M.predict(fitted, {"polymer": "PET"}) == 7.25


def test_readme_documents_the_unseen_enzyme_fallback():
    readme = (ROOT / "src/models/enzyme_prior/README.md").read_text()
    assert "Unseen-enzyme fallback" in readme
    assert "global training" in readme.lower()
    assert "never uses a polymer group" in readme.lower()
    meta = json.loads(
        (ROOT / "src/models/enzyme_prior/metadata.json").read_text())
    assert "global" in meta["prediction"].lower()
    assert "identity" in meta["inputs"].lower()
