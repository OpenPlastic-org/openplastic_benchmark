# Dataset v1.0

Derived from [PlasticDB](https://v2.plasticdb.org) release 2026.48 (CC BY 4.0). Every
record is a real published experiment. Nothing here is synthetic.

## Files

| File | Records | What a record is |
|---|---:|---|
| `optimal_temperature.jsonl` | 899 | the best temperature reported for one setting |
| `temperature_pairs.jsonl` | 12,427 | one "T1 beat T2" comparison |
| `feature_schema.json` | — | every field: type, unit, provenance, completeness |
| `metadata.json` | — | counts, SHA-256 checksums, source commit |

Sequence embeddings live in `../../features/enzyme_embeddings.parquet`, keyed by
`enzyme_id`, so the JSONL stays readable.

## How the labels were derived

Two sources, distinguished by `label_source`:

- **`A_reported` (494).** An `optimal_temperature` stated in the paper.
- **`B_sweep` (405).** The peak of a temperature sweep that tested both a lower and a
  higher temperature than the peak. Sweeps that stop before or after the peak are
  excluded, because they do not locate one.

The pairwise file keeps every within-setting comparison, including from two-point
sweeps. Those are useless for locating an optimum but valid as preferences.

## Reading the data honestly

**The target is the reported best temperature, not the physical optimum.** 93% of the
reported optima are multiples of 5 °C — grid choices rather than measurements — and only
9% of sweeps in the source bracket a peak at all. Treat ±5 °C as irreducible noise.

**Comparisons are not experiments.** A five-temperature sweep yields ten comparisons.
The 12,427 comparisons come from 1,588 experiments; use `experiment_id` when judging how
much independent evidence there is.

**PET dominates**: 65% of the optimal records. Results on other polymers rest on much
less evidence.

**`tested_temperatures` is null throughout v1.0.** The temperatures an author chose to
test bracket the answer, so exposing them as an input would leak the target. They are
kept in the schema for a future version that needs them as metadata.

**Missing is null, never zero.** A null pH means the paper did not report one.

## Regenerating

```bash
python tools/export_dataset.py --source ../openplastic --version v1.0
```

Requires a clone of the OpenPlastic modelling repository with its datasets built.
Checksums in `metadata.json` let you confirm you have the same bytes.

## Citation

> Gambarini V, Pantos O, Kingsbury JM, Weaver L, Handley KM, Lear G (2022). PlasticDB: a
> database of microorganisms and proteins linked to plastic biodegradation. *Database*,
> 2022:baac008.
