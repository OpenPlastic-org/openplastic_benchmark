# Enzyme–Polymer Lookup

Canonical temperature model `identity_polymer_baseline`.

This directory is a thin submission adapter over `scripts/baseline_models.py`, which is
the shared implementation of the identity/sequence + polymer lookup baseline for all
three tasks. The model uses only:

- enzyme identity (`enzyme_id`, or the SHA-256 of a confirmed sequence), and
- polymer identity.

It selects the most specific non-empty training tier:

```
enzyme x polymer  ->  enzyme  ->  polymer  ->  global
```

For temperature it returns three distinct 10 °C grid points chosen by weighted greedy
coverage of the selected tier's labels. For pH and degradation it returns tier-weighted
means; degradation keeps one table per endpoint.

Nothing is imputed and no label, paper id, provenance field or assay outcome reaches
the model input.
