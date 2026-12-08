"""Display selection, independent of frozen datasets, scoring and stored results.

Only explicitly configured task/results versions are curated. Archive builders keep
all their original entries. Active rosters and display names come from the shared
model catalog; ``leaderboard_models.json`` only says which IDs belong to a board, so a
rename never has to be repeated in two places.
"""
import json
from pathlib import Path

from scripts import model_catalog as catalog

POLICY_PATH = Path(__file__).resolve().parents[1] / "leaderboard_models.json"


def _selected_ids(selected):
    return {catalog.resolve(key) for key in selected}


def select_entries(entries, task, version):
    policy = json.loads(POLICY_PATH.read_text())
    selected = policy.get(task, {}).get(version)
    if selected is None:
        return entries
    ids = _selected_ids(selected)
    out = []
    for row in entries:
        canonical = catalog.resolve(row["submission_id"])
        if canonical not in ids:
            continue
        # A published board's names come from the catalog's per-version map; the
        # current display name is the fallback for active/future boards. Older
        # archives with no catalog entry keep the name stored in their result file.
        name = (catalog.version_display_name(canonical, task, version)
                or catalog.display_name(
                    canonical, task=task, fallback=row.get("submission_name")))
        out.append(dict(
            row,
            submission_id=canonical,
            submission_name=name,
        ))
    return out
