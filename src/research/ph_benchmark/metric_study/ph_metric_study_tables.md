# pH metric study — auto-generated tables

_Source: `ph_metric_study.json` (n_boot=2000, seed=0). Generated tables only; narrative and interpretation live in `PHASE11_METRIC_STUDY.md`._

## 1. Traditional + current-protocol metrics (mean ± sd over 3 repeats)

| system | MAE | RMSE | MedAE | R² | exact top-1 | exact top-3 | tol±0.5 top-1 | tol±0.5 top-3 | pairwise (res.) | retention (n) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pH-PairsEnsemble (stored) | 0.977 ± 0.025 | 1.275 ± 0.028 | 1.000 ± 0.000 | -0.112 ± 0.049 | 0.195 ± 0.002 | 0.532 ± 0.020 | 0.411 ± 0.007 | 0.824 ± 0.022 | 0.557 (56% res.) | 0.609 (n=365) |
| pH-Baseline-Prior (stored, polymer-only) | 0.986 ± 0.032 | 1.340 ± 0.072 | 1.000 ± 0.000 | -0.230 ± 0.129 | 0.186 ± 0.001 | 0.520 ± 0.009 | 0.406 ± 0.009 | 0.835 ± 0.035 | 0.542 (57% res.) | 0.609 (n=365) |
| pH-RegKernel (stored) | 1.001 ± 0.063 | 1.298 ± 0.074 | 1.000 ± 0.000 | -0.154 ± 0.133 | 0.186 ± 0.009 | 0.508 ± 0.019 | 0.387 ± 0.036 | 0.796 ± 0.031 | 0.546 (57% res.) | 0.606 (n=365) |
| constant (modal triple) | 1.353 ± 0.000 | 1.770 ± 0.000 | 1.000 ± 0.000 | -1.142 ± 0.000 | 0.237 ± 0.000 | 0.580 ± 0.000 | 0.306 ± 0.000 | 0.782 ± 0.000 | 0.629 (69% res.) | 0.676 (n=365) |
| constant (7.0/8.0/6.0) | 1.163 ± 0.000 | 1.401 ± 0.000 | 1.000 ± 0.000 | -0.342 ± 0.000 | 0.107 ± 0.000 | 0.393 ± 0.000 | 0.318 ± 0.000 | 0.712 ± 0.000 | 0.450 (57% res.) | 0.548 (n=365) |


## 2. Soft accuracy family across σ

| system | metric | σ=0.25 | σ=0.5 | σ=0.75 | σ=1.0 |
| --- | --- | --- | --- | --- | --- |
| pH-PairsEnsemble (stored) | micro_soft | 0.230 | 0.377 | 0.520 | 0.629 |
| pH-PairsEnsemble (stored) | paper_macro_soft | 0.344 | 0.462 | 0.592 | 0.690 |
| pH-PairsEnsemble (stored) | group_macro_soft | 0.223 | 0.361 | 0.498 | 0.606 |
| pH-PairsEnsemble (stored) | soft_top3 | 0.585 | 0.733 | 0.824 | 0.878 |
| pH-Baseline-Prior (stored, polymer-only) | micro_soft | 0.223 | 0.376 | 0.526 | 0.637 |
| pH-Baseline-Prior (stored, polymer-only) | paper_macro_soft | 0.347 | 0.469 | 0.603 | 0.701 |
| pH-Baseline-Prior (stored, polymer-only) | group_macro_soft | 0.217 | 0.360 | 0.501 | 0.610 |
| pH-Baseline-Prior (stored, polymer-only) | soft_top3 | 0.572 | 0.737 | 0.835 | 0.890 |
| pH-RegKernel (stored) | micro_soft | 0.220 | 0.362 | 0.508 | 0.620 |
| pH-RegKernel (stored) | paper_macro_soft | 0.337 | 0.456 | 0.588 | 0.687 |
| pH-RegKernel (stored) | group_macro_soft | 0.213 | 0.347 | 0.486 | 0.596 |
| pH-RegKernel (stored) | soft_top3 | 0.560 | 0.710 | 0.805 | 0.863 |
| constant (modal triple) | micro_soft | 0.248 | 0.311 | 0.407 | 0.500 |
| constant (modal triple) | paper_macro_soft | 0.213 | 0.315 | 0.452 | 0.565 |
| constant (modal triple) | group_macro_soft | 0.227 | 0.288 | 0.380 | 0.470 |
| constant (modal triple) | soft_top3 | 0.624 | 0.721 | 0.786 | 0.836 |
| constant (7.0/8.0/6.0) | micro_soft | 0.141 | 0.282 | 0.422 | 0.542 |
| constant (7.0/8.0/6.0) | paper_macro_soft | 0.140 | 0.248 | 0.390 | 0.512 |
| constant (7.0/8.0/6.0) | group_macro_soft | 0.132 | 0.274 | 0.422 | 0.545 |
| constant (7.0/8.0/6.0) | soft_top3 | 0.448 | 0.627 | 0.756 | 0.834 |


## 3. Candidate composite (0.40 micro / 0.30 paper-macro / 0.20 soft-top3 / 0.10 pairwise)

| σ | system | candidate score (0-100) | 95% paper-bootstrap CI | pairwise coverage |
| --- | --- | --- | --- | --- |
| s0.25 | pH-PairsEnsemble (stored) | 36.786 | [31.66, 45.06] | 0.56 |
| s0.25 | pH-Baseline-Prior (stored, polymer-only) | 36.194 | [31.22, 43.71] | 0.57 |
| s0.25 | pH-RegKernel (stored) | 35.572 | [30.71, 44.11] | 0.57 |
| s0.25 | constant (modal triple) | 35.101 | [29.15, 40.95] | 0.69 |
| s0.25 | constant (7.0/8.0/6.0) | 23.309 | [19.72, 27.40] | 0.57 |
| s0.5 | pH-PairsEnsemble (stored) | 49.178 | [46.73, 55.17] | 0.56 |
| s0.5 | pH-Baseline-Prior (stored, polymer-only) | 49.268 | [46.98, 54.25] | 0.57 |
| s0.5 | pH-RegKernel (stored) | 47.810 | [45.12, 54.39] | 0.57 |
| s0.5 | constant (modal triple) | 42.591 | [37.25, 48.73] | 0.69 |
| s0.5 | constant (7.0/8.0/6.0) | 35.733 | [32.63, 38.98] | 0.57 |
| s0.75 | pH-PairsEnsemble (stored) | 60.631 | [58.51, 66.03] | 0.56 |
| s0.75 | pH-Baseline-Prior (stored, polymer-only) | 61.248 | [59.37, 65.57] | 0.57 |
| s0.75 | pH-RegKernel (stored) | 59.527 | [57.19, 65.19] | 0.57 |
| s0.75 | constant (modal triple) | 51.823 | [46.88, 58.57] | 0.69 |
| s0.75 | constant (7.0/8.0/6.0) | 48.226 | [44.63, 51.86] | 0.57 |
| s1.0 | pH-PairsEnsemble (stored) | 69.002 | — | 0.56 |
| s1.0 | pH-Baseline-Prior (stored, polymer-only) | 69.718 | — | 0.57 |
| s1.0 | pH-RegKernel (stored) | 68.128 | — | 0.57 |
| s1.0 | constant (modal triple) | 59.955 | — | 0.69 |
| s1.0 | constant (7.0/8.0/6.0) | 58.213 | — | 0.57 |


## 4. Paired paper-clustered bootstrap contrasts

| σ | contrast (A − B) | Δ candidate score | 95% CI | P(Δ > 0) |
| --- | --- | --- | --- | --- |
| s0.25 | constant_modal - constant_neutral | 11.79 | [5.57, 17.32] | 1.000 |
| s0.25 | constant_modal - ph_baseline_prior | -1.09 | [-7.72, 3.25] | 0.301 |
| s0.25 | constant_modal - ph_pairs_ensemble | -1.68 | [-9.06, 2.52] | 0.229 |
| s0.25 | constant_modal - ph_reg_kernel | -0.47 | [-7.87, 3.87] | 0.388 |
| s0.25 | constant_neutral - ph_baseline_prior | -12.88 | [-18.83, -9.37] | 0.000 |
| s0.25 | constant_neutral - ph_pairs_ensemble | -13.48 | [-19.65, -10.23] | 0.000 |
| s0.25 | constant_neutral - ph_reg_kernel | -12.26 | [-18.93, -9.06] | 0.000 |
| s0.25 | ph_baseline_prior - ph_pairs_ensemble | -0.59 | [-2.38, 0.60] | 0.144 |
| s0.25 | ph_baseline_prior - ph_reg_kernel | 0.62 | [-2.06, 2.41] | 0.678 |
| s0.25 | ph_pairs_ensemble - ph_reg_kernel | 1.21 | [-0.43, 2.62] | 0.923 |
| s0.5 | constant_modal - constant_neutral | 6.86 | [-1.22, 15.36] | 0.952 |
| s0.5 | constant_modal - ph_baseline_prior | -6.68 | [-13.15, -1.72] | 0.004 |
| s0.5 | constant_modal - ph_pairs_ensemble | -6.59 | [-13.20, -1.95] | 0.004 |
| s0.5 | constant_modal - ph_reg_kernel | -5.22 | [-11.83, -0.79] | 0.011 |
| s0.5 | constant_neutral - ph_baseline_prior | -13.54 | [-19.95, -9.77] | 0.000 |
| s0.5 | constant_neutral - ph_pairs_ensemble | -13.44 | [-20.60, -9.60] | 0.000 |
| s0.5 | constant_neutral - ph_reg_kernel | -12.08 | [-19.86, -7.93] | 0.000 |
| s0.5 | ph_baseline_prior - ph_pairs_ensemble | 0.09 | [-1.96, 1.35] | 0.483 |
| s0.5 | ph_baseline_prior - ph_reg_kernel | 1.46 | [-1.48, 3.29] | 0.858 |
| s0.5 | ph_pairs_ensemble - ph_reg_kernel | 1.37 | [-0.17, 2.62] | 0.962 |
| s0.75 | constant_modal - constant_neutral | 3.60 | [-4.53, 13.10] | 0.800 |
| s0.75 | constant_modal - ph_baseline_prior | -9.42 | [-15.03, -4.73] | 0.000 |
| s0.75 | constant_modal - ph_pairs_ensemble | -8.81 | [-14.63, -4.47] | 0.000 |
| s0.75 | constant_modal - ph_reg_kernel | -7.70 | [-13.23, -3.83] | 0.000 |
| s0.75 | constant_neutral - ph_baseline_prior | -13.02 | [-19.32, -9.20] | 0.000 |
| s0.75 | constant_neutral - ph_pairs_ensemble | -12.41 | [-19.67, -8.41] | 0.000 |
| s0.75 | constant_neutral - ph_reg_kernel | -11.30 | [-18.85, -6.90] | 0.000 |
| s0.75 | ph_baseline_prior - ph_pairs_ensemble | 0.62 | [-1.34, 1.74] | 0.730 |
| s0.75 | ph_baseline_prior - ph_reg_kernel | 1.72 | [-0.76, 3.39] | 0.920 |
| s0.75 | ph_pairs_ensemble - ph_reg_kernel | 1.10 | [-0.18, 2.28] | 0.956 |


## 5. System ranking per metric

| metric | ranking (best → worst) |
| --- | --- |
| candidate_s0.25 | pH-PairsEnsemble > pH-Baseline-Prior > pH-RegKernel > constant > constant |
| candidate_s0.5 | pH-Baseline-Prior > pH-PairsEnsemble > pH-RegKernel > constant > constant |
| candidate_s0.75 | pH-Baseline-Prior > pH-PairsEnsemble > pH-RegKernel > constant > constant |
| candidate_s1.0 | pH-Baseline-Prior > pH-PairsEnsemble > pH-RegKernel > constant > constant |
| exact_top1 | constant > pH-PairsEnsemble > pH-Baseline-Prior > pH-RegKernel > constant |
| exact_top2 | constant > pH-RegKernel > pH-PairsEnsemble > pH-Baseline-Prior > constant |
| exact_top3 | constant > pH-PairsEnsemble > pH-Baseline-Prior > pH-RegKernel > constant |
| group_macro_soft_s0.25 | constant > pH-PairsEnsemble > pH-Baseline-Prior > pH-RegKernel > constant |
| group_macro_soft_s0.5 | pH-PairsEnsemble > pH-Baseline-Prior > pH-RegKernel > constant > constant |
| group_macro_soft_s0.75 | pH-Baseline-Prior > pH-PairsEnsemble > pH-RegKernel > constant > constant |
| group_macro_soft_s1.0 | pH-Baseline-Prior > pH-PairsEnsemble > pH-RegKernel > constant > constant |
| micro_soft_s0.25 | constant > pH-PairsEnsemble > pH-Baseline-Prior > pH-RegKernel > constant |
| micro_soft_s0.5 | pH-PairsEnsemble > pH-Baseline-Prior > pH-RegKernel > constant > constant |
| micro_soft_s0.75 | pH-Baseline-Prior > pH-PairsEnsemble > pH-RegKernel > constant > constant |
| micro_soft_s1.0 | pH-Baseline-Prior > pH-PairsEnsemble > pH-RegKernel > constant > constant |
| pairwise | constant > pH-PairsEnsemble > pH-RegKernel > pH-Baseline-Prior > constant |
| paper_macro_soft_s0.25 | pH-Baseline-Prior > pH-PairsEnsemble > pH-RegKernel > constant > constant |
| paper_macro_soft_s0.5 | pH-Baseline-Prior > pH-PairsEnsemble > pH-RegKernel > constant > constant |
| paper_macro_soft_s0.75 | pH-Baseline-Prior > pH-PairsEnsemble > pH-RegKernel > constant > constant |
| paper_macro_soft_s1.0 | pH-Baseline-Prior > pH-PairsEnsemble > pH-RegKernel > constant > constant |
| retention_mean_retention | constant > pH-PairsEnsemble > pH-Baseline-Prior > pH-RegKernel > constant |
| soft_top3_s0.25 | constant > pH-PairsEnsemble > pH-Baseline-Prior > pH-RegKernel > constant |
| soft_top3_s0.5 | pH-Baseline-Prior > pH-PairsEnsemble > constant > pH-RegKernel > constant |
| soft_top3_s0.75 | pH-Baseline-Prior > pH-PairsEnsemble > pH-RegKernel > constant > constant |
| soft_top3_s1.0 | pH-Baseline-Prior > pH-PairsEnsemble > pH-RegKernel > constant > constant |
| tol0.25_top1 | constant > pH-PairsEnsemble > pH-Baseline-Prior > pH-RegKernel > constant |
| tol0.5_top1 | pH-PairsEnsemble > pH-Baseline-Prior > pH-RegKernel > constant > constant |
| tol0.5_top2 | constant > pH-RegKernel > pH-PairsEnsemble > pH-Baseline-Prior > constant |
| tol0.5_top3 | pH-Baseline-Prior > pH-PairsEnsemble > pH-RegKernel > constant > constant |
| tol0.75_top1 | pH-PairsEnsemble > pH-Baseline-Prior > pH-RegKernel > constant > constant |
| tol1.0_top1 | pH-Baseline-Prior > pH-PairsEnsemble > pH-RegKernel > constant > constant |
| top1_mae | pH-PairsEnsemble > pH-Baseline-Prior > pH-RegKernel > constant > constant |
| top1_median_ae | constant > constant > pH-Baseline-Prior > pH-RegKernel > pH-PairsEnsemble |
| top1_r2 | pH-PairsEnsemble > pH-RegKernel > pH-Baseline-Prior > constant > constant |
| top1_rmse | pH-PairsEnsemble > pH-RegKernel > pH-Baseline-Prior > constant > constant |


## 6. Agreement with the candidate ranking

| metric ranking vs candidate σ=0.5 ranking | Kendall τ |
| --- | --- |
| candidate_s0.25 | 0.80 |
| candidate_s0.75 | 1.00 |
| candidate_s1.0 | 1.00 |
| exact_top1 | 0.20 |
| exact_top2 | -0.20 |
| exact_top3 | 0.20 |
| group_macro_soft_s0.25 | 0.20 |
| group_macro_soft_s0.5 | 0.80 |
| group_macro_soft_s0.75 | 0.80 |
| group_macro_soft_s1.0 | 0.80 |
| micro_soft_s0.25 | 0.20 |
| micro_soft_s0.5 | 0.80 |
| micro_soft_s0.75 | 0.80 |
| micro_soft_s1.0 | 0.80 |
| pairwise | 0.00 |
| paper_macro_soft_s0.25 | 1.00 |
| paper_macro_soft_s0.5 | 1.00 |
| paper_macro_soft_s0.75 | 1.00 |
| paper_macro_soft_s1.0 | 1.00 |
| retention_mean_retention | 0.20 |
| soft_top3_s0.25 | 0.20 |
| soft_top3_s0.5 | 0.80 |
| soft_top3_s0.75 | 1.00 |
| soft_top3_s1.0 | 1.00 |
| tol0.25_top1 | 0.20 |
| tol0.5_top1 | 0.60 |
| tol0.5_top2 | -0.20 |
| tol0.5_top3 | 1.00 |
| tol0.75_top1 | 0.60 |
| tol1.0_top1 | 0.80 |
| top1_mae | 0.60 |
| top1_median_ae | -0.40 |
| top1_rmse | 0.40 |


## 7. Grid-resolution perturbation (all recommendations shifted)

| system | perturbation | exact top-1 | tol±0.25 | tol±0.5 | tol±0.75 | micro soft σ=0.5 | MAE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| pH-PairsEnsemble (stored) | base | 0.195 | 0.202 | 0.411 | 0.416 | 0.377 | 0.977 |
| pH-PairsEnsemble (stored) | shift+0.25 | 0.000 | 0.263 | 0.267 | 0.622 | 0.358 | 1.056 |
| pH-PairsEnsemble (stored) | shift-0.25 | 0.000 | 0.343 | 0.351 | 0.530 | 0.381 | 0.996 |
| pH-PairsEnsemble (stored) | shift+0.5 | 0.062 | 0.065 | 0.474 | 0.477 | 0.338 | 1.137 |
| pH-Baseline-Prior (stored, polymer-only) | base | 0.186 | 0.195 | 0.406 | 0.414 | 0.376 | 0.986 |
| pH-Baseline-Prior (stored, polymer-only) | shift+0.25 | 0.000 | 0.241 | 0.247 | 0.640 | 0.353 | 1.078 |
| pH-Baseline-Prior (stored, polymer-only) | shift-0.25 | 0.000 | 0.351 | 0.363 | 0.530 | 0.388 | 0.988 |
| pH-Baseline-Prior (stored, polymer-only) | shift+0.5 | 0.049 | 0.051 | 0.475 | 0.480 | 0.337 | 1.172 |
| pH-RegKernel (stored) | base | 0.186 | 0.194 | 0.387 | 0.391 | 0.362 | 1.001 |
| pH-RegKernel (stored) | shift+0.25 | 0.000 | 0.236 | 0.241 | 0.601 | 0.338 | 1.099 |
| pH-RegKernel (stored) | shift-0.25 | 0.000 | 0.337 | 0.344 | 0.522 | 0.376 | 0.996 |
| pH-RegKernel (stored) | shift+0.5 | 0.044 | 0.047 | 0.450 | 0.455 | 0.318 | 1.199 |
| constant (modal triple) | base | 0.237 | 0.240 | 0.306 | 0.308 | 0.311 | 1.353 |
| constant (modal triple) | shift+0.25 | 0.000 | 0.255 | 0.258 | 0.319 | 0.256 | 1.586 |
| constant (modal triple) | shift-0.25 | 0.000 | 0.288 | 0.290 | 0.501 | 0.334 | 1.240 |
| constant (modal triple) | shift+0.5 | 0.017 | 0.018 | 0.269 | 0.270 | 0.180 | 1.818 |
| constant (7.0/8.0/6.0) | base | 0.107 | 0.113 | 0.318 | 0.323 | 0.282 | 1.163 |
| constant (7.0/8.0/6.0) | shift+0.25 | 0.000 | 0.272 | 0.276 | 0.517 | 0.332 | 1.067 |
| constant (7.0/8.0/6.0) | shift-0.25 | 0.000 | 0.152 | 0.159 | 0.415 | 0.235 | 1.313 |
| constant (7.0/8.0/6.0) | shift+0.5 | 0.152 | 0.163 | 0.471 | 0.475 | 0.370 | 0.976 |


## 8. Analytical anchor: perfect model with a fixed offset from the label

| model = truth + offset | exact top-1 | tol±0.5 | soft σ=0.25 | soft σ=0.5 | soft σ=0.75 | soft σ=1.0 |
| --- | --- | --- | --- | --- | --- | --- |
| err_0.0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| err_0.25 | 0.000 | 1.000 | 0.607 | 0.882 | 0.946 | 0.969 |
| err_0.5 | 0.000 | 1.000 | 0.135 | 0.607 | 0.801 | 0.882 |


## 9. Dominant papers and leave-largest-paper-out stability

| paper | records (3 repeats pooled) | share |
| --- | --- | --- |
| paper_0259 | 666 | 26.6% |
| paper_0205 | 450 | 18.0% |
| paper_1288 | 192 | 7.7% |
| paper_1313 | 39 | 1.6% |
| paper_1609 | 36 | 1.4% |
| — all remaining papers — | 1119 |  |

| system | candidate score (full) | without largest paper | Δ |
| --- | --- | --- | --- |
| pH-PairsEnsemble (stored) | 49.18 | 51.21 | +2.03 |
| pH-Baseline-Prior (stored, polymer-only) | 49.27 | 50.91 | +1.64 |
| pH-RegKernel (stored) | 47.81 | 49.98 | +2.17 |
| constant (modal triple) | 42.59 | 40.98 | -1.61 |
| constant (7.0/8.0/6.0) | 35.73 | 36.53 | +0.80 |


## 10. Per-group soft top-1 (σ=0.5)

| pH group (of true label) | n | pH-PairsEnsemble | pH-Baseline-Prior | pH-RegKernel | constant | constant |
| --- | --- | --- | --- | --- | --- | --- |
| acidic | 501 | 0.022 | 0.007 | 0.020 | 0.000 | 0.208 |
| alkaline | 687 | 0.188 | 0.187 | 0.213 | 0.918 | 0.000 |
| mildly_alkaline | 633 | 0.762 | 0.819 | 0.768 | 0.227 | 0.117 |
| near_neutral | 681 | 0.471 | 0.425 | 0.386 | 0.007 | 0.772 |


## 11. Error-bucket profile of the top-1 recommendation

| system | |err| bucket of top-1 | share | soft σ=0.25 | soft σ=0.5 | soft σ=0.75 | tol±0.5 hit |
| --- | --- | --- | --- | --- | --- | --- |
| pH-PairsEnsemble | 0 | 19.7% | 1.000 | 1.000 | 1.000 | 1.00 |
| pH-PairsEnsemble | (0.0, 0.25] | 0.4% | 0.726 | 0.923 | 0.965 | 1.00 |
| pH-PairsEnsemble | (0.25, 0.5] | 20.5% | 0.141 | 0.611 | 0.803 | 1.00 |
| pH-PairsEnsemble | (0.5, 0.75] | 0.7% | 0.032 | 0.412 | 0.673 | 0.00 |
| pH-PairsEnsemble | (0.75, 1.0] | 31.3% | 0.000 | 0.140 | 0.416 | 0.00 |
| pH-PairsEnsemble | (1.0, 1.5] | 6.4% | 0.000 | 0.012 | 0.138 | 0.00 |
| pH-PairsEnsemble | (1.5, 99.0] | 21.1% | 0.000 | 0.000 | 0.021 | 0.00 |
| pH-Baseline-Prior | 0 | 18.7% | 1.000 | 1.000 | 1.000 | 1.00 |
| pH-Baseline-Prior | (0.0, 0.25] | 0.8% | 0.754 | 0.931 | 0.969 | 1.00 |
| pH-Baseline-Prior | (0.25, 0.5] | 21.7% | 0.141 | 0.610 | 0.803 | 1.00 |
| pH-Baseline-Prior | (0.5, 0.75] | 0.8% | 0.035 | 0.423 | 0.681 | 0.00 |
| pH-Baseline-Prior | (0.75, 1.0] | 34.9% | 0.000 | 0.139 | 0.415 | 0.00 |
| pH-Baseline-Prior | (1.0, 1.5] | 5.0% | 0.000 | 0.011 | 0.135 | 0.00 |
| pH-Baseline-Prior | (1.5, 99.0] | 18.0% | 0.000 | 0.000 | 0.018 | 0.00 |
| pH-RegKernel | 0 | 17.6% | 1.000 | 1.000 | 1.000 | 1.00 |
| pH-RegKernel | (0.0, 0.25] | 0.8% | 0.739 | 0.927 | 0.967 | 1.00 |
| pH-RegKernel | (0.25, 0.5] | 16.1% | 0.145 | 0.613 | 0.804 | 1.00 |
| pH-RegKernel | (0.5, 0.75] | 0.4% | 0.032 | 0.412 | 0.673 | 0.00 |
| pH-RegKernel | (0.75, 1.0] | 34.7% | 0.000 | 0.137 | 0.413 | 0.00 |
| pH-RegKernel | (1.0, 1.5] | 9.5% | 0.000 | 0.013 | 0.140 | 0.00 |
| pH-RegKernel | (1.5, 99.0] | 21.0% | 0.000 | 0.000 | 0.020 | 0.00 |
| constant | 0 | 23.7% | 1.000 | 1.000 | 1.000 | 1.00 |
| constant | (0.0, 0.25] | 0.2% | 0.825 | 0.952 | 0.978 | 1.00 |
| constant | (0.25, 0.5] | 6.6% | 0.135 | 0.607 | 0.801 | 1.00 |
| constant | (0.5, 0.75] | 0.2% | 0.020 | 0.375 | 0.647 | 0.00 |
| constant | (0.75, 1.0] | 20.6% | 0.000 | 0.138 | 0.414 | 0.00 |
| constant | (1.0, 1.5] | 16.2% | 0.000 | 0.013 | 0.141 | 0.00 |
| constant | (1.5, 99.0] | 32.4% | 0.000 | 0.000 | 0.013 | 0.00 |
| constant | 0 | 10.7% | 1.000 | 1.000 | 1.000 | 1.00 |
| constant | (0.0, 0.25] | 0.6% | 0.726 | 0.923 | 0.965 | 1.00 |
| constant | (0.25, 0.5] | 20.5% | 0.144 | 0.613 | 0.804 | 1.00 |
| constant | (0.5, 0.75] | 0.5% | 0.047 | 0.459 | 0.706 | 0.00 |
| constant | (0.75, 1.0] | 29.1% | 0.000 | 0.138 | 0.414 | 0.00 |
| constant | (1.0, 1.5] | 9.8% | 0.000 | 0.013 | 0.142 | 0.00 |
| constant | (1.5, 99.0] | 28.8% | 0.000 | 0.000 | 0.025 | 0.00 |


## 12. Temperature annex (stored predictions, no retraining, no protocol change)

| temperature model (stored, unmodified) | MAE °C | R² | exact top-1 | tol±5 top-1 | soft σ=2.5 | soft σ=5 | soft σ=7.5 | paper-macro soft σ=5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline_plastic_only | 13.64 | -0.444 | 0.201 | 0.306 | 0.223 | 0.309 | 0.415 | 0.242 |
| openplastic_coverage_ensemble | 8.28 | 0.406 | 0.299 | 0.473 | 0.335 | 0.460 | 0.588 | 0.437 |
| openplastic_coverage_ensemble_inner4 | 8.48 | 0.377 | 0.294 | 0.463 | 0.328 | 0.454 | 0.582 | 0.432 |
| openplastic_coverage_ensemble_pazy | 8.41 | 0.374 | 0.300 | 0.475 | 0.336 | 0.462 | 0.588 | 0.433 |
| openplastic_coverage_ensemble_pazy_inner4 | 8.49 | 0.365 | 0.296 | 0.467 | 0.330 | 0.456 | 0.585 | 0.431 |
| openplastic_coverage_ensemble_v1_0_1 | 8.50 | 0.373 | 0.292 | 0.464 | 0.327 | 0.453 | 0.581 | 0.433 |
| openplastic_coverage_ensemble_v2 | 8.57 | 0.372 | 0.285 | 0.457 | 0.320 | 0.447 | 0.577 | 0.424 |
| openplastic_reg_kernel | 8.44 | 0.393 | 0.291 | 0.464 | 0.326 | 0.451 | 0.580 | 0.410 |

