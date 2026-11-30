# Dataset v1.0.1

v1.0.1 combines deduplicated OpenPlastic v1.0 benchmark labels with supplementary PAZY evidence. Scoring protocol remains v1.0. Historical v1.0 data and results are unchanged.

| File | Records | Use |
|---|---:|---|
| optimal_temperature.jsonl | 899 | Scored optimum labels |
| temperature_pairs.jsonl | 12,418 | Scored temperature preferences |
| pazy_assays.jsonl | 1,489 | Supplementary assays, not benchmark labels |
| combined.jsonl | 14,806 | Typed union of the three record types |

Nine exact OpenPlastic comparison duplicates were removed. The OpenPlastic payloads and IDs are otherwise preserved. 6,251 PAZY assays sharing normalized DOI and broad polymer family with OpenPlastic were moved to the [overlap archive](../pazy_openplastic_candidate/excluded_overlaps.jsonl). This broad rule can exclude different assays; it does not confirm identical experiments.

The [audit](../pazy_openplastic_candidate/README.md) records the comparison and [provenance](../pazy_openplastic_candidate/manifest.json) identifies the inputs. `combined.jsonl` and `pazy_assays.jsonl` use the typed envelope described in that audit. The combined file is an alternative representation, not extra observations to append to the other three files.

PAZY temperatures are assay conditions, not demonstrated optima. PAZY assays are not loaded into benchmark training, splits, evaluation or embeddings. No optimum or pairwise labels were inferred from their free text. Treat use of this supplement by submissions as external data and assess paper-level leakage. The scored files retain the v1.0 label definitions and null handling.

OpenPlastic data: CC BY 4.0, PlasticDB release 2026.48; see metadata.json for citation. PAZY's supplied export has no licence declaration; the OpenPlastic licence is not applied to PAZY.

Regenerate this release in a fresh checkout using `python tools/build_v1_0_1.py`, then `python tools/make_splits.py --version v1.0.1` and `python tools/make_statistics.py --version v1.0.1`. The builder verifies the candidate manifest and refuses to overwrite an existing release.
