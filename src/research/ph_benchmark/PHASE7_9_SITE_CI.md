# Phases 7–9 — website, leaderboard and CI for the pH task

Multi-task extension. The frozen temperature surface is untouched in behaviour:
`configs/config.yaml`, `scripts/make_leaderboard.py`, `scripts/make_statistics.py`,
`scripts/verify_results.py`, `scripts/validate_submission.py` and the temperature evaluator
are unmodified; the pH task gets parallel, clearly named tools, and the workflows
dispatch on a `task` field that defaults to temperature.

## Website (`index.html`)

- Task pills in the header (Temperature | Optimal pH); `?task=ph` selects the pH task,
  all pH copy/units are JS-driven from a `COPY` config whose temperature strings are
  byte-identical to the previous static text (default view unchanged).
- `?task=ph` fetches `results/ph/<version>/leaderboard.json` + `statistics.json`,
  renders pH units (`0.98 pH`), pH group breakdowns, the interior-only metrics rows,
  pH data downloads and the four pH macro groups.
- Verified in-browser in both task modes (leaderboard table, detail rows, stats, group
  bars, zero console errors; screenshots taken).
- Fixed a **pre-existing temperature bug** found while verifying: for v0.0.1,
  `supplement.combined_records` is `null` and `renderStats` called
  `.toLocaleString()` on it, throwing inside `catch {/* statistics are optional */}` —
  so the temperature stats section silently never rendered on the live v0.0.1 page.
  Now null-guarded for both tasks. No displayed number changes on any version whose
  statistics carry the field.

## Leaderboard / statistics builders

- `scripts/make_ph_leaderboard.py` — reads `results/ph/<version>/models/*.json`, ranks
  with the shared `rank_entries` and the pH config's tie-break/metric-direction lists,
  writes `results/ph/v0.1.0/leaderboard.{json,csv}`. Only completed 15-evaluation runs
  are listed; no score is ever invented. Adds `interior_top1/3` and `by_label_source`
  to the flattened rows.
- `scripts/make_ph_statistics.py` — `results/ph/v0.1.0/statistics.json`: counts,
  pH distribution, the four macro groups with record/paper counts, optimum-type
  distribution (172 interior / 168 boundary_high / 25 boundary_low / 8 near-tie),
  per-fold composition, feature completeness, PAZY provenance counts.

## CI (`.github/workflows/`)

- `validate.yml` — per changed submission, `metadata.json.task` dispatches:
  `optimal_ph` → `scripts/validate_ph_submission.py`, else the temperature validator
  (unchanged path). Both are fixture-only (no real labels).
- `evaluate.yml` — same dispatch for evaluation: pH submissions run
  `python -m benchmark.ph_evaluate --dataset-version v0.1.0`; temperature submissions
  run the frozen evaluator exactly as before. Results upload as two artifacts
  (`results-temp-*` / `results-ph-*`); the publish job downloads them into their own
  trees, re-verifies (`scripts/verify_results.py` / `scripts/verify_ph_results.py`), and
  rebuilds only the task(s) that were evaluated.
- `publish.yml` — manual rebuild gains a `task` choice (temperature | optimal_ph).
- Workflow YAML parse-checked; full pytest suite green after the edits.

## New pH CI tools

- `scripts/validate_ph_submission.py` — fixture validator bound to the pH grid and the
  pH feature schema (the temperature validator would wrongly fail a correct pH model:
  its fixtures use the temperature grid). All three pH baselines pass.
- `scripts/verify_ph_results.py` — imports the generic `verify()` from the temperature
  verifier and binds it to the pH config and `results/ph/` path; re-checks protocol
  shape and recomputes the score from the metrics. 3/3 result files verified.
- pH submissions declare `"task": "optimal_ph"` in `metadata.json` (the three
  baselines do; absent/anything else = temperature, so existing submissions are
  unaffected).

## Docs

- `README.md` — new "Second task: optimal pH (trial)" section (task definition, source
  split, independence guarantees, trial status, headroom note, links to the protocol
  and dataset card). No leaderboard claims until results are published.
- `CONTRIBUTING.md` — pH starting point, the `task` metadata field, and the
  pH-specific validate/evaluate commands.
