"""Display selection, independent of frozen datasets, scoring and stored results.

Only explicitly configured task/results versions are curated. Archive builders keep
all their original entries. Display names preserve the previous website's naming.
"""
import json
from pathlib import Path

POLICY_PATH = Path(__file__).resolve().parents[1] / "leaderboard_models.json"


def select_entries(entries, task, version):
    policy = json.loads(POLICY_PATH.read_text())
    selected = policy.get(task, {}).get(version)
    if selected is None:
        return entries
    return [dict(row, submission_name=selected[row["submission_id"]])
            for row in entries if row["submission_id"] in selected]
