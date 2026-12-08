# AGENTS.md

Guidance for AI coding agents in this repository. The benchmark design and data caveats
are documented in `README.md` and `CONTRIBUTING.md`; this file only covers what agents
tend to get wrong.

## Environment

- Run everything through `.venv/bin/python` from the repo root. Bare `python` lacks the
  dependencies and `python -m benchmark.evaluate` fails with `ModuleNotFoundError`.
  Setup: `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`.
- CI runs Python 3.11 on ubuntu-latest. There is no Makefile, lint, or typecheck config;
  `pytest tests/ -q` is the whole gate (~3 s, includes leakage and metric tests).

## Commands

- Tests: `.venv/bin/python -m pytest tests/ -q`
- Validate a submission exactly as CI does (synthetic fixtures, no real labels):
  `.venv/bin/python scripts/validate_submission.py --model submissions/<name>`
- Official evaluation: `.venv/bin/python -m benchmark.evaluate --model submissions/<name>`
  - Add `--limit-folds 2` to smoke-test quickly — its scores are not comparable to the
    leaderboard and are rejected at publication.
  - It writes `results/<version>/models/<name>.json` by default. Do not commit local run
    artifacts in `results/`: the publish workflow re-verifies and rebuilds those files.
    Use `--out` to write elsewhere.
- Preview the leaderboard page (it fetches JSON, so `file://` will not work):
  `python -m http.server 8742` from the repo root.

## Frozen by protocol

`benchmark/config.yaml` (temperature grid 20–90 °C in 10 °C steps, 5 °C tolerance, macro
groups, score weights) and `splits/v1.0.1/cross_paper.json` are frozen for protocol v1.0.
Published dataset versions (`dataset/v1.0`, `dataset/v1.0.1`) and their results are
immutable — corrections land in a new version. Never tweak grid, tolerances, groups,
weights, splits, or past results to move a number.

## Submissions (the usual work)

- Start from `submissions/baseline_plastic_only/` — a complete working model, not a
  skeleton. The directory name becomes the submission id: lowercase with underscores.
- `model.py` implements `train(optimal_data, pairwise_data)` and `predict(model, sample)`,
  which must return exactly three distinct temperatures from the grid, best first — the
  evaluator rejects duplicates, off-grid or non-finite values.
- Fit everything inside `train`: scaling, imputation, feature selection, hyperparameters.
  `train` receives `paper_id` so you can hold back whole papers for validation. Fitting
  on the full dataset is leakage and makes the score meaningless rather than high.
- Seed randomness; stay under 30 min and 8 GB per fold (limits in `config.yaml`).
- Required files: `model.py`, `metadata.json` (at minimum `name`, `version`, `author`,
  `description`, and `external_data`/`pretrained_models` as lists — `[]` if none),
  `README.md`, plus `requirements.txt` when you need extra packages (CI installs it).
  Declare external data and pretrained models: BRENDA-trained predictors overlap these
  labels and the splits cannot detect it.
- A submission PR contains only the submission directory — never bundle edits to
  `dataset/`, `splits/`, `benchmark/` or `results/`.

## CI flow (see .github/workflows/)

- `validate.yml` on PRs: pytest plus `validate_submission.py` on changed submissions
  (fixtures only, read-only). Merge to `main` under `submissions/**` triggers
  `evaluate.yml`: the `evaluate` job runs the full 3 repeats × 5 folds with no
  credentials on disk, then the separate `publish` job re-verifies every result file
  (`scripts/verify_results.py`), rebuilds statistics and leaderboard
  (`scripts/make_statistics.py`, `scripts/make_leaderboard.py --version <v>`), and commits.
- Only changed submissions are re-evaluated; existing results keep their scores.

## Gotchas

- An untracked `openplastic_benchmark/` directory inside this repo (if present) is a
  duplicate copy of the repository, not tracked content — grep hits and edits there are
  wasted. Work only at the repo root.
- Published pH results are frozen in place: `results/ph/v0.1.0/` (ph_v0.2 archive),
  `results/ph/v0.2.0/` (ph_v0.3 archive) and `results/ph/v0.3.0/` (ph_v0.4 archive)
  must never be overwritten — the evaluator, verifier and leaderboard builder default to
  `results_version` from `benchmark/ph_config.yaml` (currently `v0.5.0`), and a protocol
  change means a new results directory, not a rewrite. Same rule for datasets:
  `dataset/ph/v0.1.0/` is frozen; corrections land in a new version with its own
  anchored splits (`scripts/make_ph_splits.py --anchor-from <old>` keeps every existing
  paper's fold).
- pH inputs use `benchmark/ph_feature_schema.json`, enforced for optimal and pairwise
  training and prediction. Never expose buffer text/type/concentration/derived pH.
  The dataset files and their archival schemas stay unchanged; `results/ph/v0.4.0/`
  is archived and buffer-free evaluations live in `results/ph/v0.5.0/`.
- Unified degradation results live in `results/biodegradation/v0.0.11/`;
  `results/biodegradation/v0.1.0/` is the frozen Data 1.6 archive. Evaluate with
  `scripts/evaluate_unified_degradation.py`, and pass `--version` explicitly to the
  degradation verifier and leaderboard builder. Mass loss, depolymerization and
  conversion are fitted and scored separately; the current board also reports a
  declared weighted summary (45% mass loss, 45% depolymerization, 10% conversion)
  without pooling raw percentage labels. Conversion has six papers, so four shared
  folds carry no labels for that endpoint.
- Missing values are `null`, never zero-filled. PAZY assays in `combined.jsonl` are
  excluded from training and scoring. Pairwise comparisons are not optima (12,418 pairs
  from 1,588 experiments). Field semantics, including which features are known before an
  experiment runs, live in `dataset/v1.0.1/feature_schema.json` — only pre-experiment
  features are legitimate model inputs.
- Enzyme sequence embeddings ship separately in `features/enzyme_embeddings.parquet`,
  keyed by `enzyme_id`.
- Where headroom is: the plastic-only baseline already reaches ~71% top-3 because labels
  concentrate at 40–60 °C; 40% of the score is macro accuracy, so the ≤30 °C and >70 °C
  tails are what beat the bar. `results/<version>/leaderboard.json` is the data source
  for `index.html` (GitHub Pages, no build step).
