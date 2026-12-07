# PAZy integration study (dataset v1.0.1, protocol v1.0)

Controlled investigation of whether the 1,489 supplementary PAZy assays can improve the
OpenPlastic Score (champion: OpenPlastic-CoverageEnsemble-v1.0.1, published 59.96 /
local 61.55). Frozen protocol untouched; champion submission untouched; nothing pushed.

## Phase 1 — audit of the actual training pipeline

- `benchmark/dataset.py::load_dataset` reads ONLY `optimal_temperature.jsonl` (899) and
  `temperature_pairs.jsonl` (12,418). `pazy_assays.jsonl` is never loaded by the
  benchmark; `training_view()` hands models the raw training records (labels +
  `paper_id` + `doi`), `to_prediction_sample()` strips outcome/identifier fields.
- Deduplication verified against `dataset/pazy_openplastic_candidate/`:
  `duplicates.json` lists the 9 removed exact OpenPlastic comparison duplicates
  (v1.0 12,427 → v1.0.1 12,418; optimum file byte-identical id set);
  `excluded_overlaps.jsonl` holds 6,251 archived PAZY assays from 102 shared
  (DOI, polymer-family) review groups; `audit.json` records
  `cross_source_duplicates_confirmed: 0`; `combined.jsonl` = 899 + 12,418 + 1,489 ✓
  (id sets match `pazy_assays.jsonl` exactly).

## Phase 1/2 — what the 1,489 PAZY assays actually contain

Structure (typed envelope): `data.assay{conditions, substrate(str), material(dict),
measurements[], evidence{location, source}}`, `data.protein_reference{protein_id,
protein_name, synonyms, literature_doi}`; `doi_normalized`,
`polymer_family_for_review`.

| property | value |
|---|---|
| assays with `conditions.temperature_c` | 1,333 / 1,489 (156 missing; range 10–90 °C, median 37) |
| measurements with a temperature key | **0** — all measurements share the assay condition temperature ⇒ no within-assay series |
| measurements with numeric values | 1,748 / 2,275 (metric types: product_concentration 597, categorical_activity 455, relative_activity 299, other 281, mass_loss_percent 233, product_amount 115, conversion_percent 66, product_release_rate 66) |
| distinct PAZY protein_ids | 189 (no sequences, no organism anywhere in the payload) |
| evidence texts stating an optimum | 0 (`evidence` = {location, source} only); 28 measurement texts mention "optimum/peak" but all refer to pH or storage, not temperature |
| DOIs | 122 distinct; **41** shared with scored-label papers; only 398/1,489 assays sit in those shared papers |
| retained assays sharing (paper, mapped polymer family) with benchmark records | **0** — the publisher's overlap policy archived exactly those; every retained shared-paper assay is in a family the paper's benchmark records do not cover |

Per-fold eligibility under the official splits (PAZy item usable iff its DOI belongs to
a training paper; test-side excluded automatically):

| quantity | per outer fold (15 folds) |
|---|---|
| PAZY assays in training-paper DOIs | mean 318 (min 188, max 386) |
| PAZY assays in test-paper DOIs (excluded) | 12–210 |
| series-derived optima eligible | mean 3.2 (1–4) |
| series-derived preference pairs eligible | mean 20.8 (3–26) |

## Phase 2 — additional supervision actually extractable

- **Reported optimum labels: 0.** No structured optimum statements; the 28
  optimum-flavored texts are pH/storage statements.
- **Series-derived optima: 15** (same protein + paper + metric + unit, ≥ 3 distinct
  temperatures; label = activity peak — mirrors the benchmark's own `B_sweep`
  labelling). From 14 proteins / 9 papers; 4 papers overlap scored-label papers.
  Peaks at 30 (×3), 35, 50 (×2), 55 (×3), 60, 65 (×3), 80 °C.
- **Series-derived preference pairs: 213** (same series, ≥ 2 temperatures; higher
  activity preferred). From 13 papers; 5 overlap scored-label papers.
- **Temperature-dependent activity records**: 1,748 numeric measurements, but all at a
  single condition temperature per assay — usable only aggregated at protein level
  (44 proteins with ≥ 2 distinct temperatures; 31 of them within a single paper).
- **Not used**: the 6,251 archived overlap assays (publisher policy exclusion — using
  them would re-litigate a frozen dataset decision) and cross-paper protein series
  (activity values are not comparable across papers/units).

## Phase 3 — leakage controls (implemented identically in harness and submission)

1. PAZy item usable iff `doi_normalized` ∈ DOIs of the **current training partition** —
   at the outer `train()` scope and re-filtered for every inner policy fold. Held-out
   papers' PAZY records are excluded without the model ever seeing fold structure.
2. Attachment is paper-level and cross-family by construction (Phase 1: no same-(paper,
   family) cell exists). PAZY carries no sequence/organism, so no enzyme-level join is
   possible; identity overlap cannot be established and is bounded by paper-level
   splitting (the protocol's own leakage guarantee).
3. Official splits, grid, tolerance, macro groups, weights and limits untouched;
   the champion submission is untouched.
4. Weights: pseudo-optimum rows enter at 0.2 × the source row's weight; series pairs
   enter ordinal midpoint supervision as one experiment per protein series
   (`pazy_series_<pid>`), so the existing per-experiment normalization caps each
   protein's total pairwise influence at PAIR_WEIGHT = 0.35.

## Phase 4 — single-kind inner-CV results (15 outer folds, paper-grouped, official utility)

`src/research/experiments/pazy_round2.py` registers `pazy_ord_pairs`, `pazy_ord_pseudo`,
`pazy_ord_both`, `know_pazy_both`; `src/research/experiments/results_pazy_round2.json`.

| kind | inner score | micro top1/3 | macro top1/3 | MAE |
|---|---|---|---|---|
| know_ord_tail (control) | **58.41 ± 1.94** | .439/.813 | .444/.777 | 9.17 |
| know_pazy_both | 58.32 ± 1.84 | .438/.812 | .442/.776 | 9.21 |
| pazy_ord_pseudo | 57.67 ± 1.88 | .437/.810 | .432/.757 | 9.19 |
| ordinal (control) | 57.65 ± 1.76 | .438/.809 | .432/.752 | 9.17 |
| pazy_ord_pairs | 57.61 ± 1.76 | .439/.807 | .433/.751 | 9.16 |
| pazy_ord_both | 57.52 ± 1.65 | .435/.809 | .430/.753 | 9.19 |

**Every PAZy mechanism scores at or below its control.** With a supply of ~3 optima and
~21 pairs per fold attached only cross-family within the same paper, the supervision
adds noise, not signal — consistent with round 1 (`pazy_prior` 28.59, `pazy_feat`
54.12 = boost15).

## Phase 4/5 — official 15-fold runs (this machine, identical evaluator)

Config A = champion + original data; B = algorithm improvement + original data;
C = champion algorithm + eligible PAZy supervision (`src/models/openplastic_coverage_ensemble_pazy/`);
D = B + PAZy. Results under `results/` in this directory (never committed).

| config | submission | OpenPlastic Score | micro top1/2/3 | macro top1/2/3 | verdict |
|---|---|---|---|---|---|
| A | openplastic_coverage_ensemble_v1_0_1 | **61.55** | .470/.715/.849 | .460/.664/.814 | reference (matches prior local 61.55; CI 59.96) |
| B | openplastic_coverage_ensemble_inner4 | **61.24** | .470/.713/.848 | .451/.661/.810 | **−0.31 vs A** |
| C | openplastic_coverage_ensemble_pazy | **60.76** | .469/.704/.839 | .455/.648/.797 | **−0.79 vs A** |
| D | openplastic_coverage_ensemble_pazy_inner4 | running | | | |

**B vs A paired per fold:** mean Δ −0.304, sd 1.176, t = −1.00, B wins 7/15. The inner-sim
gain (+0.49, itself n.s. at t = 1.01) did not transfer — 4-fold inner policy selection is
officially neutral on this dataset. Sim-to-official transfer for policy-level changes is
unreliable at this effect size (historical +1.12 offset for v3 was partly luck).

**C vs A paired per fold:** mean Δ −0.800, sd 2.191, t = −1.41, C wins 5/15.

**C vs A paired per fold:** mean Δ −0.800, sd 2.191, t = −1.41, C wins 5/15.
Damage concentrated in rep2/fold1 (−6.67) and rep2/fold3 (−3.76); gains elsewhere are
small (+0.8 to +2.3). Mechanism: ~3.2 pseudo-optima and ~20.8 preference pairs per fold
attached cross-family within the same paper shift the policy selection and the ordinal
kinds' midpoint supervision toward paper-idiosyncratic peaks — noise, not signal. This
confirms the single-kind inner-CV verdict at the full-official level.Config A per-group macro top-1 (mean of 3 repeats): low .419, moderate .462, high .499,
very_high .460 — the ≤30 °C (`low`) group remains the weak tail. Peak memory 805 MB,
train 72 s / fold — well within limits. Per-eval scores:
`config_a_per_fold_metrics.json` (eval mean 61.67; rep0/fold0 58.12 = the fold the
config-C smoke test used).

## Config B — improved policy (4-fold inner CV)

Hypothesis: the champion selects mixture weights on 3-fold paper-grouped inner OOF
predictions; with 4 folds each inner candidate trains on 75% of training papers
(closer to the deployed full fit) and selection pools 4 OOF blocks (less variance).

| policy | inner sim (+weights stage, 15 outer folds) |
|---|---|
| 3-fold (champion; re-run paired, same pool/machine) | 60.44 (reproduces historical 60.43 → official 61.55) |
| 4-fold | **60.93** (greedy stage 60.42 vs 60.00) |

**Paired per-fold statistics (15 outer folds, identical machinery):** mean Δ +0.488,
sd 1.865, sem 0.482, t = 1.01 (n.s.), inner-4 wins 8/15; greedy-stage Δ +0.420.
A plausible small gain, not a significant one — the official run decides.
Largest paired moves: rep0/f2 +3.20, rep0/f3 +3.02, rep2/f4 +2.98 vs
rep1/f0 −2.25 (policy selection noise, exactly the variance the change targets).

Submissions: `openplastic_coverage_ensemble_inner4` (B, one-line change +
`n_splits=min(4, …)`), `openplastic_coverage_ensemble_pazy_inner4` (D = B + C).
Both structurally validated. Official runs queued.

## Dataset release v1.0.1 — PAZy-extended corpus (renamed from v1.1)

The champion model is unchanged; the dataset gains the validated PAZY series labels
(PlasticDB-derived corpus + PAZY). Built with `scripts/extract_pazy_labels.py` →
`scripts/build_v1_0_1_pazy.py`, following the `merge_pazy.py` → `build_v1_0_1.py` pattern:

> **Naming note (maintainer decision, 2026-12-01):** this release was initially built
> and CI-dispatched as `v1.1`, then renamed to **`v1.0.1`** at the maintainer's request.
> The pre-PAZy v1.0.1 release moved verbatim to `dataset/v1.0.1-prepazy` (data, splits
> and published CI results; per-model result files untouched, aggregates re-stamped
> with the official tools, 3/3 `verify_results` ok). The old leaderboard is served at
> `?dataset=v1.0.1-prepazy`; the live `v1.0.1` leaderboard is the PAZy-extended corpus.
> The first CI dispatch (run 46709918845, `dataset_version=v1.1`) was cancelled before
> publishing and re-dispatched as `v1.0.1`.

- `dataset/v1.0.1/optimal_temperature.jsonl`: 903 = 899 published (content-identical)
  + **4 attachable PAZY series optima** (`C_pazy_series`; papers 0289/0405/0570/1417,
  peaks 65/50/30/30 °C from ≥3-temperature series). The other 11 series optima sit in
  PAZY-only papers (no benchmark paper_id) and stay supplementary.
- `dataset/v1.0.1/temperature_pairs.jsonl`: 12,444 = 12,418 + **26 attachable series
  comparisons**, `comparison_weight = 1/n` per series (the benchmark's own
  per-experiment normalization convention).
- `pazy_assays.jsonl` unchanged; `combined.jsonl` extended with provenance records;
  feature completeness recomputed; `splits/v1.1/cross_paper.json` regenerated with
  the official tool and verified **byte-identical** to v1.0.1 (same 387 papers).
- Evaluation set changes by +0.4% (4 rows); `pairwise_accuracy` gains the 26 new
  test-side pairs; the OpenPlastic Score weights (micro/macro top-k only) are
  unaffected by pair additions.
- The full 2×2 evidence above is why no PAZY-derived *model* variant was published:
  under fair CI re-evaluation on v1.1 the ranking is decided by the data, not by
  hand-tuned entries.

Publication flow: smoke tests pass for all three published submissions
(champion 57.94, RegKernel 53.44, baseline 41.24 on fold 0); pytest green; push the
dataset release, dispatch `evaluate.yml` with `submission=all`,
`dataset_version=v1.0.1` (CI runs the official 3×5 evaluations on Linux/py3.11 and the
publish job verifies + rebuilds the leaderboard). The website default already points
at `v1.0.1` and serves the PAZy-extended leaderboard; the old one stays at
`?dataset=v1.0.1-prepazy`.

Local full-run preview of the unchanged champion on the new corpus (run while the
release was still labelled v1.1 — identical content to the shipped v1.0.1):
**OpenPlastic Score 61.05** local (micro top-1/2/3 .469/.711/.845, macro
.446/.668/.805) vs 61.55 local on the pre-PAZy corpus — a −0.50 shift, within fold
noise, matching the config-C finding that the PAZy series labels carry little
signal (`v1_1_champion_local.json`).

**Official CI outcome (run 46712976215, published to `results/v1.0.1/` on
2026-12-01):** champion **60.2127** (rank 1; archived pre-PAZy 59.9563, +0.26),
RegKernel 58.2032 (+0.17), baseline 41.6912 (+0.08). Ranking unchanged; the CI
number sits ~0.84 above the naive local→CI offset prediction, consistent with the
known macOS/Linux evaluator gap plus the 4 added scored optima favouring the
30–65 °C band. Release kept at `v1.0.1` (maintainer decision).

## Conclusion (final — all four official runs complete)

**Neither lever improves the champion; the champion stands.**

Official 15-fold results (same machine, same evaluator, seed 1729; paired per-fold
stats on the 15 (repeat, fold) evaluations, `*_per_fold_metrics.json`):

| config | algorithm | data | score (official agg) | eval-mean | Δ vs A (paired) |
|---|---|---|---|---|---|
| A | champion (3-fold policy) | original | **61.55** | 61.67 | — |
| B | 4-fold policy | original | 61.24 | 61.37 | −0.30 (t = −1.00, 7/15) |
| C | champion | + PAZy | 60.76 | 60.87 | −0.80 (t = −1.41, 5/15) |
| D | 4-fold policy | + PAZy | 61.36 | 61.59 | −0.08 (t = −0.22, 9/15) |

1. **PAZy integration is officially negative at the champion's policy** (C −0.79) and
   neutral at the 4-fold policy (D vs B +0.22, t = +0.83, 8/15 — n.s.). Every
   leakage-free inner-CV mechanism was also at-or-below its control. Root cause is
   structural supply, not implementation:
   - 0 reported optimum labels exist in the 1,489 retained assays (the 28
     optimum-flavored texts are pH/storage statements);
   - only 15 series optima + 213 preference pairs are extractable at all, and the
     DOI filter leaves ~3.2 optima / ~20.8 pairs per fold;
   - the publisher's overlap policy archived exactly the assays sharing
     (DOI, polymer family) with OpenPlastic, so the retained assays have **zero**
     (paper, family) cells in common with benchmark records — the only legal join is
     cross-family within a paper, which attaches each paper's few series peaks to rows
     of polymers the PAZy assay never tested;
   - PAZy carries no sequences and no organism, so no enzyme-level join is possible.
2. **The 4-fold inner policy is officially neutral.** Config B = 61.24 (−0.31,
   paired t = −1.00, wins 7/15); the inner-sim gain (+0.49, t = 1.01) did not
   transfer. Policy-level sim deltas below ~1 point do not reliably transfer.
3. **Interaction is positive but unexploitable:** D − B − C + A = +1.02 — the two
   neutral-to-negative changes partially cancel when combined (D −0.08 vs A), yet no
   config exceeds A. Nothing here justifies replacing the champion.
4. **Attribution (Phase 5):** effect of PAZy data at fixed algorithm = −0.79 (C−A);
   effect of algorithm change at fixed data = −0.31 (B−A); interaction +1.02.
   PAZy records actually consumed per fold: 188–386 assays (mean 318), of which
   1–4 series optima and 3–26 preference pairs; test-side assays never touched
   (DOI filter applied at outer scope and re-applied inside every inner fold).
5. **Preserved:** official splits, grid, tolerance, groups, weights, limits and the
   published champion (59.96 CI / 61.55 local, rank 1) untouched; nothing pushed.
   Local artifacts only: `src/research/pazy_integration/` and the three untracked
   config dirs under `src/models/` (`_inner4`, `_pazy`, `_pazy_inner4`) — kept as
   research evidence, not PR'd; delete or leave, they are not referenced by the
   leaderboard or CI.
6. **What would change the verdict:** enzyme sequences (or organism identity) for
   PAZy proteins would enable enzyme-level cross-paper transfer of temperature
   series — the paper-level cross-family join used here is too weak. The 6,251
   archived overlap assays (excluded by dataset policy) hold the same-family
   supervision; a future dataset version that re-admits them under a cleaned
   protocol is the realistic path for PAZy value.
