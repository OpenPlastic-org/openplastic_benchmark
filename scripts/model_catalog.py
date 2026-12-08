"""Read the canonical model catalog and resolve historical model identifiers.

The catalog is deliberately data-only so the website and the Python tools can share
one source of truth. Canonical IDs are stable directory/result keys; display names are
for humans; aliases keep old names resolving after a rename.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
CATALOG_PATH = ROOT / "model_catalog.json"


@lru_cache(maxsize=1)
def load_catalog() -> dict[str, Any]:
    return json.loads(CATALOG_PATH.read_text())


def _alias_index(catalog: dict[str, Any] | None = None) -> dict[str, str]:
    catalog = catalog or load_catalog()
    index: dict[str, str] = {}
    for canonical_id, entry in (catalog.get("models") or {}).items():
        canonical = entry.get("canonical_id") or canonical_id
        for value in (canonical_id, canonical, entry.get("name"),
                      *(entry.get("aliases") or [])):
            if isinstance(value, str) and value:
                index.setdefault(value.casefold(), canonical)
    return index


def resolve(model_id: str, catalog: dict[str, Any] | None = None) -> str:
    """Return the canonical ID for a canonical ID, alias or historical display name."""
    if not isinstance(model_id, str):
        return model_id
    catalog = catalog or load_catalog()
    models = catalog.get("models") or {}
    if model_id in models:
        return models[model_id].get("canonical_id") or model_id
    return _alias_index(catalog).get(model_id.casefold(), model_id)


def entry(model_id: str, task: str | None = None,
          catalog: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """Return a catalog entry, merged with its task-specific override when present."""
    catalog = catalog or load_catalog()
    canonical = resolve(model_id, catalog)
    base = (catalog.get("models") or {}).get(canonical)
    if base is None:
        return None
    merged = dict(base)
    override = (base.get("task_overrides") or {}).get(task) if task else None
    if override:
        merged.update(override)
    return merged


def display_name(model_id: str, task: str | None = None,
                 fallback: str | None = None,
                 catalog: dict[str, Any] | None = None) -> str:
    found = entry(model_id, task=task, catalog=catalog)
    if found and found.get("display_name"):
        return str(found["display_name"])
    return fallback or str(model_id)


def version_display_name(model_id: str, task: str, version: str,
                         catalog: dict[str, Any] | None = None) -> str | None:
    """Display name for one results version, or None to use the current name.

    Archived boards keep the names they were published under; only versions listed in
    ``tasks.<task>.version_names`` override the catalog's current display_name.
    """
    catalog = catalog or load_catalog()
    task_entry = (catalog.get("tasks") or {}).get(task) or {}
    names = (task_entry.get("version_names") or {}).get(version) or {}
    canonical = resolve(model_id, catalog)
    return names.get(canonical) or names.get(model_id)


def active_ids(task: str, version: str | None = None,
               catalog: dict[str, Any] | None = None) -> list[str]:
    catalog = catalog or load_catalog()
    task_entry = (catalog.get("tasks") or {}).get(task) or {}
    if version and version in (task_entry.get("versions") or {}):
        return list(task_entry["versions"][version])
    return list(task_entry.get("active") or [])


def excluded_ids(task: str, catalog: dict[str, Any] | None = None) -> list[str]:
    catalog = catalog or load_catalog()
    task_entry = (catalog.get("tasks") or {}).get(task) or {}
    return list(task_entry.get("excluded") or [])


def has_version(task: str, version: str,
                catalog: dict[str, Any] | None = None) -> bool:
    catalog = catalog or load_catalog()
    task_entry = (catalog.get("tasks") or {}).get(task) or {}
    return version in (task_entry.get("versions") or {})
