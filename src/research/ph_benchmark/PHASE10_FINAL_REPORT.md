# Phase 10 — Final report: the optimal-pH benchmark

All ten phases of the pH brief are complete. The temperature benchmark is untouched in
behaviour; every pH artifact lives in its own namespace. **Nothing is committed or
pushed** — the working tree holds the whole feature for review, on branch
`feature/optimal-ph-benchmark`.

## What was built (phases → artifacts)

| phase | artifact |
|---|---|
| 1. Audit | `src/research/ph_benchmark/PHASE1_PHASE2_AUDIT.md` — reusable-components map; corrected data audit (PlasticDB `properties.optimal_ph` = 495 objects; PAZY sweeps minable only from the archived overlap pool) |
| 2. Dataset | `dataset/ph/v0.1.0/` — 834 optima (469 A_reported + 365 C_pazy_series), 3,491 pairs, 7,740 provenance assays, feature schema, dataset card, sha256 manifest; built by `scripts/extract_pazy_ph_labels.py` + `scripts/build_ph_dataset.py` |
| 3. Protocol | `configs/ph_config.yaml` (grid pH 3–11, tolerance ±0.5, 4 macro groups, pH-specific score weights — see changelog) + `benchmark/ph_task.py` + `src/research/ph_benchmark/PHASE3_PROTOCOL.md`; pinned by `tests/test_ph_protocol.py` |
| 4–6. Baselines | `src/models/ph_baseline_prior` (49.75, reference), `ph_pairs_ensemble` (50.22), `ph_reg_kernel` (48.74) — full official 3×5 protocol runs via `benchmark/ph_evaluate.py`; results in `results/ph/v0.1.0/models/` |
| 7. Site/leaderboard | `index.html` task toggle (`?task=ph`), `scripts/make_ph_leaderboard.py`, `scripts/make_ph_statistics.py`; verified in-browser in both tasks |
| 8–9. CI/docs | task dispatch in `validate.yml`/`evaluate.yml`/`publish.yml`, `scripts/validate_ph_submission.py`, `scripts/verify_ph_results.py`, README + CONTRIBUTING sections; `src/research/ph_benchmark/PHASE7_9_SITE_CI.md` |
| 10. Report | this file |

## The task in one paragraph

Given pre-experiment features for an enzyme/organism–polymer pairing, return the 3 most
promising pH values from the integer grid 3–11; a recommendation counts within ±0.5 pH.
Labels: 469 PlasticDB reported optima (CC BY 4.0, sequences joined by id) + 365 PAZY
sweep optima (v2 condition-aware standard with pH swept; 47 % boundary maxima, flagged;
single assay pH values never interpreted as optima). Sequences are optional by design
(PAZY attaches only via exact name+DOI match). Score at the time: the temperature
task's formula family with pH-specific weights (55 % micro / 45 % macro; 60 % on the
first pick, 90 % on the first two — superseded by the ph_v0.3 soft blend, see
Addendum 2). Evaluation:
paper-grouped 3 repeats × 5 folds over the union of both pH files, leakage asserted on
every fold, out-of-fold predictions pooled within repeat.

## Headline numbers (trial protocol ph_v0.2 at the time; superseded by ph_v0.3 — see Addendum 2)

| model | score | lift vs prior | headroom | micro top-1/3 | macro top-1/3 | MAE (pH) |
|---|---:|---:|---:|---|---|---:|
| pH-PairsEnsemble | **50.22** | +0.47 | 0.9% | .411 / .824 | .392 / .796 | 0.98 |
| pH-Baseline-Prior *(reference)* | 49.75 | — | — | .406 / .835 | .389 / .831 | 0.99 |
| pH-RegKernel | 48.74 | −1.00 | −2.0% | .387 / .796 | .371 / .770 | 1.00 |

Repeat-to-repeat sd of the score: 1.0 (prior) / 1.3 (ensemble) / 3.8 (kernel) — the
ensemble's +0.47 lead is suggestive, not conclusive; the tail metrics below are where
real separation will show.

Findings that matter for future submissions:

- **The prior is the bar** — polymer-only counts nearly win. pH labels concentrate
  harder than temperature labels (75 % of records are PET; 75 % of optima sit in two
  macro groups), and greedy coverage exploits the ±0.5 tolerance on PET's 7.5–8.5 mass.
- **The tails are the headroom** (mirrors the temperature task's guidance): pooled
  top-1 accuracy is 0.8–2 % in the acidic group (≤ 6.5) and 8–12 % in the strongly
  alkaline group (> 8.5), versus 82–88 % for mildly alkaline. The baselines recommend
  the PET-centred 8.0/9.0/6–7 triple almost everywhere.
- **The pairwise file pays off modestly**: the pair-trained utility gives the ensemble
  the best score and the best pairwise diagnostic (0.659 vs 0.642 for the regressor).
- **Features did not beat the prior out-of-fold** — an honest negative result on a
  228-paper dataset with heavy PAZY-side missingness.

## Guarantees kept

- Frozen temperature surface: `configs/config.yaml`, temperature splits/results/CI
  defaults byte-identical; the temperature evaluator, validator, leaderboard,
  statistics and verify tools unmodified; `tests/` for the temperature task all pass
  unchanged (58 pre-existing tests; 101 total now).
- No label fabrication anywhere: PAZY rows carry only conditions their source provides
  (null, never zero); the website renders only scores from completed official runs.
- Provenance: every pH row traces to `ph_assays.jsonl`; archived-overlap reuse flagged
  per row (`in_temperature_overlap`); cross-source same-enzyme pairs flagged
  (9, all concordant); PAZY licence still undeclared and stated as such everywhere.
- Grid/macro groups/tolerances frozen for `ph_v0.2` at the time; the score blend was
  subsequently replaced by the ph_v0.3 soft blend (Addendum 2), which also froze with
  its results. Any change means a new pH protocol version (same governance as the
  temperature task).

## Addendum — leaderboard redesign (ph_v0.1 → ph_v0.2)

Made before first publication at the reviewer's request: under ph_v0.1 the entire pH
board spanned 1.7 points and the best model led the polymer-only prior by +0.10 —
inside repeat-to-repeat noise — so "improved over the baseline" was unreadable.

**Why the board compressed.** Not the tolerance (±0.5 on a 1.0-step grid is
structurally identical to ±5 on a 10-step grid) but concentration: PET is 75 % of
records, so every model's three picks blanket the same popular band; micro top-3
saturates at 0.80–0.84 for all three baselines and carries 25 % of the ph_v0.1 score
while discriminating almost nothing.

**Change 1 — weights follow the signal** (.35/.15/.05/.25/.15/.05): first pick 60 % of
the score, first two 90 %, third 10 %; micro/macro 55/45. Projected and then confirmed
by re-running all three baselines: ensemble-vs-prior lead +0.10 → +0.47, prior-vs-kernel
gap widens, board spread ~1.5 points (the residual compression is honest — the shipped
models are close).

**Change 2 — the baseline becomes 'par'.** `ph_config.yaml` declares
`leaderboard.reference_submission: ph_baseline_prior`; the builder emits
`lift_over_prior` and `skill_vs_prior` (= lift / (100 − reference score), the share of
the headroom above the prior that a model captures) with their own ranked boards and
CSV columns; the site pins the prior as a styled reference row, adds a
"vs. baseline" column with signed colouring, and each model's detail view gains
per-group top-3 deltas against the reference (where the real differentiation hides:
near-neutral top-3 +29 pt for the ensemble, acidic −40 pt). Missing reference → null
columns, never an invented one.

**What would actually move the needle:** cracking the tails. Acidic top-1 is 0.8–2 %
and strongly-alkaline 8–12 % against ~88 % for mildly alkaline; a model that lifts the
tail groups moves macro top-1 and the per-group deltas far more than any re-weighting
can.

## Validation status

- `tests/test_ph_dataset.py` (15): manifest checksums, label/grid/ids, sweep flags,
  pair validity, schema excludes `ph`, sequence policy, split coverage/disjointness,
  fold leakage, pair↔sweep consistency.
- `tests/test_ph_protocol.py` (28): config sanity (weights sum, tolerance = half step,
  groups tile pH, temperature config untouched), dataset↔config consistency, macro
  viability policy, sample cleanliness, all-15-folds leakage on real data, metric
  math in pH units, validator rejections.
- Full suite: **101 passed**. All three pH baselines pass fixture validation; all
  three result files pass result verification; workflows parse; both site tasks
  verified in a real browser.

## Known limitations (also in the dataset card)

- Two PAZY papers hold ~90 % of the sweep optima → per-fold test composition varies
  (461 vs 46 test records across folds of the same repeat).
- Boundary maxima dominate the PAZY labels (47 %); the true peak may lie outside the
  swept range — interior-only metrics are reported alongside the official ones.
- PlasticDB pH optima are often characterized on model substrates (pNP esters);
  `provenance.reported_substrate` records that, `polymer` the interaction's polymer.
- Tm features reuse the temperature release's imputation (joined by enzyme_id); no new
  imputer was fitted for pH.
- `results/ph/` artifacts are local build outputs; they publish through the same
  evaluate→verify→rebuild→commit pipeline as temperature results once merged.

## Suggested merge shape

A single PR `feature/optimal-ph-benchmark → main` containing: `dataset/ph/v0.1.0/`,
`splits/ph/v0.1.0/`, `benchmark/ph_{config.yaml,task.py,evaluate.py}`, the three
`src/models/ph_*`, `scripts/{extract_pazy_ph_labels,build_ph_dataset,make_ph_splits,
make_ph_statistics,make_ph_leaderboard,validate_ph_submission,verify_ph_results}.py`,
`tests/test_ph_{dataset,protocol}.py`, the `index.html`/README/CONTRIBUTING edits, the
workflow edits, and `src/research/ph_benchmark/PHASE*.md`. On merge, `evaluate.yml` will
re-evaluate the three pH submissions on CI and commit the published leaderboard.
`results/ph/` may be included or left to CI to regenerate — CI re-verifies either way.
