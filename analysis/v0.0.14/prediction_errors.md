# Prediction errors

Out-of-fold errors from the published `v0.0.14` result files. Temperature uses the official 5 C tolerance; pH error is diagnostic under the measured-activity score; degradation errors are in percentage points and each endpoint is kept separate.

## Temperature

| Model | N | Top-1 MAE (C) | Top-3 min MAE (C) | Top-1 @5 C | Top-3 @5 C |
|---|---:|---:|---:|---:|---:|
| Enzyme Prior | 2775 | 12.16 | 4.46 | 36.7% | 73.3% |
| Ridge Regression | 2775 | 9.20 | 3.42 | 41.8% | 82.8% |
| LightGBM | 2775 | 8.76 | 3.27 | 43.7% | 83.2% |

**By enzyme identity coverage (Top-1 / scalar MAE):**

| Model | Seen in training | Unseen / fallback |
|---|---:|---:|
| Enzyme Prior | 7.07 (n=760) | 14.08 (n=2015) |
| Ridge Regression | 7.53 (n=760) | 9.83 (n=2015) |
| LightGBM | 7.19 (n=760) | 9.35 (n=2015) |

Full per-group breakdowns are in `prediction_errors.json`.

## Optimal pH

| Model | N | MAE (pH) | RMSE (pH) | within 0.5 | within 1.0 |
|---|---:|---:|---:|---:|---:|
| Enzyme Prior | 5949 | 0.91 | 1.17 | 42.3% | 58.2% |
| Ridge Regression | 5949 | 1.14 | 1.47 | 26.1% | 53.5% |
| LightGBM | 5949 | 0.91 | 1.16 | 38.9% | 60.7% |

**By enzyme identity coverage (Top-1 / scalar MAE):**

| Model | Seen in training | Unseen / fallback |
|---|---:|---:|
| Enzyme Prior | 0.92 (n=640) | 0.91 (n=5309) |
| Ridge Regression | 0.93 (n=640) | 1.17 (n=5309) |
| LightGBM | 0.83 (n=640) | 0.91 (n=5309) |

Full per-group breakdowns are in `prediction_errors.json`.

## Degradation

| Model | Endpoint | N | MAE (pp) | Bias (pp) |
|---|---|---:|---:|---:|
| Enzyme Prior | mass_loss_percent | 6453 | 29.12 | -0.58 |
| Enzyme Prior | depolymerization_percent | 5346 | 29.22 | -1.57 |
| Enzyme Prior | conversion_percent | 3930 | 34.29 | 33.66 |
| Ridge Regression | mass_loss_percent | 6453 | 31.43 | 2.59 |
| Ridge Regression | depolymerization_percent | 5346 | 31.85 | -1.66 |
| Ridge Regression | conversion_percent | 3930 | 37.85 | 37.67 |
| LightGBM | mass_loss_percent | 6453 | 28.42 | -2.43 |
| LightGBM | depolymerization_percent | 5346 | 29.39 | -2.34 |
| LightGBM | conversion_percent | 3930 | 26.62 | 25.99 |

**By enzyme identity coverage (Top-1 / scalar MAE):**

| Model | Seen in training | Unseen / fallback |
|---|---:|---:|
| Enzyme Prior | 29.46 (n=7264) | 31.29 (n=8465) |
| Ridge Regression | 29.82 (n=7264) | 36.06 (n=8465) |
| LightGBM | 28.76 (n=7264) | 27.91 (n=8465) |

Full per-group breakdowns are in `prediction_errors.json`.

