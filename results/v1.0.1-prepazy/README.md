# Results v1.0.1-prepazy (archived)

The pre-PAZy v1.0.1 dataset release was renamed to `v1.0.1-prepazy` on 2026-12-01 when
the PAZY-extended corpus took the `v1.0.1` name (maintainer decision). The dataset
files moved verbatim to [`dataset/v1.0.1-prepazy/`](../../dataset/v1.0.1-prepazy/README.md)
and the splits to `splits/v1.0.1-prepazy/`; the per-model result files in `models/`
are the original CI evaluations (dataset then named `v1.0.1`) and are unmodified.
Only the derived aggregates (`leaderboard.json`, `leaderboard.csv`,
`statistics.json`) were regenerated with `tools/make_statistics.py` and
`tools/make_leaderboard.py --version v1.0.1-prepazy`.

| rank | submission | OpenPlastic Score |
|---|---|---:|
| 1 | OpenPlastic-CoverageEnsemble-v1.0.1 | 59.96 |
| 2 | OpenPlastic-RegKernel | 58.04 |
| 3 | Baseline-PlasticOnly | 41.62 |

View on the site with `?dataset=v1.0.1-prepazy`. The live `v1.0.1` leaderboard is the
PAZy-extended corpus.
