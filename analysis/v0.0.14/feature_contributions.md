# Feature contributions

One illustrative model per task is fitted on the first shared fold (repeat 0, fold 0). Importances are model-native and normalised within each model: absolute standardised Ridge coefficients or LightGBM gain. They describe how the fitted model uses its inputs; they are not causal effects and they do not change any score.

## Temperature

| Model | Input family | Share of attribution |
|---|---|---:|
| Enzyme Prior | enzyme identity only | 21.7% of test records matched a training identity; 78.3% used the global prior |
| Ridge Regression | organism and taxonomy | 33.6% |
| Ridge Regression | other schema features | 21.5% |
| Ridge Regression | ESM-2 sequence embedding | 17.3% |
| Ridge Regression | polymer identity | 9.6% |
| Ridge Regression | assay conditions | 8.9% |
| Ridge Regression | missingness indicator | 5.7% |
| Ridge Regression | melting-temperature context | 3.4% |
| LightGBM | ESM-2 sequence embedding | 63.8% |
| LightGBM | melting-temperature context | 15.2% |
| LightGBM | assay conditions | 12.2% |
| LightGBM | other schema features | 5.4% |
| LightGBM | organism and taxonomy | 3.0% |
| LightGBM | polymer identity | 0.5% |

**Ridge Regression top features:** `f:family_29` (2.3%), `f:measurement_type_clear_zone_diameter` (1.8%), `f:genus_Cladosporium` (1.7%), `top:polymer_PBAT` (1.6%), `f:esm_delta_norm` (1.6%), `f:genus___missing__` (1.6%), `f:tm_self` (1.5%), `missing:f:thermo_lineage` (1.5%), `f:esm_pc2` (1.5%), `f:esm_pc1` (1.4%)

**LightGBM top features:** `tm_filled` (8.9%), `log_time_h` (7.0%), `ph` (5.0%), `esm_pc11` (4.8%), `esm_pc10` (4.6%), `esm_pc14` (4.3%), `esm_pc6` (4.1%), `esm_pc8` (3.9%), `esm_pc3` (3.8%), `esm_pc12` (3.7%)

## Optimal pH

| Model | Input family | Share of attribution |
|---|---|---:|
| Enzyme Prior | enzyme identity only | 24.1% of test records matched a training identity; 75.9% used the global prior |
| Ridge Regression | organism and taxonomy | 31.3% |
| Ridge Regression | other schema features | 24.8% |
| Ridge Regression | ESM-2 sequence embedding | 13.9% |
| Ridge Regression | assay conditions | 10.9% |
| Ridge Regression | missingness indicator | 9.8% |
| Ridge Regression | polymer identity | 6.1% |
| Ridge Regression | melting-temperature context | 3.2% |
| LightGBM | ESM-2 sequence embedding | 62.0% |
| LightGBM | assay conditions | 18.6% |
| LightGBM | other schema features | 10.1% |
| LightGBM | melting-temperature context | 6.8% |
| LightGBM | organism and taxonomy | 2.2% |
| LightGBM | polymer identity | 0.2% |

**Ridge Regression top features:** `missing:f:seq_len` (2.9%), `f:esm_delta_norm` (2.3%), `f:method_category_chromatography` (2.0%), `f:log_time_h` (1.8%), `missing:f:log_time_h` (1.5%), `f:esm_pc9` (1.5%), `f:substrate_form_ground/shredded material` (1.5%), `f:genus_Rhodococcus` (1.4%), `f:genus___missing__` (1.3%), `missing:f:tm_parent` (1.3%)

**LightGBM top features:** `assay_temperature_c` (12.9%), `esm_pc7` (7.6%), `log_time_h` (5.7%), `seq_len` (4.3%), `esm_pc14` (4.2%), `esm_dpc0` (3.5%), `esm_pc10` (3.5%), `esm_pc8` (3.4%), `esm_pc4` (3.3%), `esm_pc5` (3.3%)

## Degradation

| Model | Input family | Share of attribution |
|---|---|---:|
| Enzyme Prior | enzyme identity only | 72.3% of test records matched a training identity; 27.7% used the global prior |
| Ridge Regression | sequence composition | 70.1% |
| Ridge Regression | ESM-2 sequence embedding | 17.1% |
| Ridge Regression | polymer identity | 11.0% |
| Ridge Regression | polymer class | 0.9% |
| Ridge Regression | missingness indicator | 0.8% |
| LightGBM | sequence composition | 78.9% |
| LightGBM | ESM-2 sequence embedding | 12.2% |
| LightGBM | polymer identity | 8.3% |
| LightGBM | polymer class | 0.6% |

