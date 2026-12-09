# Enzyme Prior

Canonical shared baseline `enzyme_prior` for temperature, optimal pH and degradation.

This model deliberately uses **enzyme identity only**:

- `enzyme_id` when the record carries one, otherwise
- the SHA-256 digest of the confirmed `enzyme_sequence`.

It never reads the polymer, sequence composition, ESM components, organism, assay
conditions or the target. There are no fitted weights and no embeddings.

## What it learns

Training builds one table per enzyme identity from the current fold's labels:

| Task | Per-enzyme table | Prediction |
| --- | --- | --- |
| Temperature | counts of reported best temperatures | three distinct 20–90 °C grid points chosen by greedy label coverage within 5 °C |
| Optimal pH | mean reported best pH | one continuous pH value |
| Degradation | one mean per endpoint | one percentage for the requested endpoint |

Degradation keeps mass loss, depolymerization and conversion in separate tables, so raw
percentage labels are never pooled across endpoints.

## Unseen-enzyme fallback

If an enzyme identity never appears in the training fold — or if a record has neither an
`enzyme_id` nor a confirmed sequence — the model falls back to the **global training
prior**:

- temperature: the fold-wide reported-best-temperature counts, decoded with the same
  greedy coverage rule;
- optimal pH: the fold-wide mean best pH;
- degradation: the fold-wide mean for that endpoint.

The fallback never uses a polymer group and never borrows another enzyme's table. This is
the difference from the four-tier `Enzyme–Polymer Lookup`, which falls back through
enzyme, polymer and global.

Everything is fitted inside `train`, so the held-out papers of the outer fold never
contribute to an enzyme table or to the global prior.
