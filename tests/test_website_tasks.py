"""The unified site serves temperature, pH and biodegradation from one page."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _read(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def test_index_navigation_exposes_all_three_tasks():
    page = _read("index.html")
    assert 'href="?task=temperature"' in page
    assert 'href="?task=ph"' in page
    assert 'href="?task=biodegradation"' in page
    assert 'data-task="degradation"' in page
    assert "biodegradation.html" not in page


def test_index_routes_biodegradation_to_the_degradation_task():
    page = _read("index.html")
    assert "TASK_PARAM === 'biodegradation'" in page
    assert "TASK === 'degradation' ? 'results/biodegradation'" in page
    assert "TASK_KEY = TASK === 'ph' ? 'optimal_ph' : TASK === 'degradation'" in page


def test_degradation_renderer_keeps_every_published_board_schema():
    page = _read("index.html")
    assert "Array.isArray(board.models)" in page
    assert "board.weighted_score" in page
    assert "board.endpoints" in page
    assert "Degradation Index" in page


def test_old_biodegradation_page_redirects_and_preserves_query_parameters():
    page = _read("biodegradation.html")
    assert "params.set('task', 'biodegradation')" in page
    assert "location.replace" in page
    assert "index.html?' + params.toString()" in page
    assert 'http-equiv="refresh"' in page
