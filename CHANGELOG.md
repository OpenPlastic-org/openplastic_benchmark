# Changelog

## v0.0.1

- Reorganised the repository into `data/`, `src/`, `configs/`, `runs/`, `scripts/`, website files and `tests/`, keeping compatibility links for old paths.
- Added immutable, timestamped run tracking with `runs/registry.json` and `runs/latest.json`.
- Imported published temperature, pH and biodegradation results as read-only legacy metadata under `runs/legacy/`.
- Added the unified `data/master/v0.0.1` dataset with temperature, pH and degradation views, a shared paper-level split, and preserved missing labels/provenance.
- Historical datasets, results, protocols and website URLs are unchanged.
