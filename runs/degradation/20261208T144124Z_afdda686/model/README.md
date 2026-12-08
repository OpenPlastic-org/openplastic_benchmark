# Biodegradation-SeqPoly

An independently fitted scalar regressor for each biodegradation measurement endpoint.
Only enzyme sequence, the 16 supplied ESM-2 sequence PCs, polymer identity and polymer
class are model inputs. Composition, log sequence length and 64 deterministic hashed
dipeptide fractions are computed directly from the sequence. No enzyme/source IDs,
measurement endpoint, temperature, pH, buffer, time, enzyme concentration, assay
metadata or provenance enters the encoder. Endpoint routing happens in the evaluator;
no endpoint is used as a predictive feature.

Inside each outer training fold, three-fold GroupKFold holds back entire training
papers. The fixed search considers a training-median prior, Ridge (alpha 10/100),
Extra Trees (128 trees, minimum leaf size 3/12), and histogram gradient boosting
(absolute-error loss, 150 iterations, 7/15 leaves, learning rate .05, L2 10).
The two best candidates may be blended at weights 0/.25/.5/.75/1, selected on their
inner out-of-fold MAE. The selected candidates are then refitted on all outer
training rows. Candidate ordering, seed 2026 and numerical thread count 1 are fixed.
There is no tuning against outer evaluation scores, and no early-stopping split of
individual records. All preprocessing is fitted afresh in each inner/outer fit:
drop all-missing embedding columns, median-impute with missingness indicators,
standardize, and one-hot encode polymer categories; unseen categories are ignored.
Only fixed, label-free sequence calculations are cached globally.

Predictions are clipped to the valid percentage interval [0,100]. Existing ESM-2
components were calculated upstream; no new model weights or data are downloaded.
Paper splits do not exclude cross-paper sequence homology. Omitting assay conditions
makes this a prediction of reported outcomes across conditions, not a kinetic rate.

```sh
.venv/bin/python -m benchmark.biodegradation_evaluate --model src/models/biodegradation_seqpoly
.venv/bin/python scripts/verify_biodegradation_results.py
.venv/bin/python scripts/make_biodegradation_leaderboard.py
```

## Full evaluation

All 15 folds per endpoint completed; each of the 5,243 labels has one OOF prediction
in every repeat (45 endpoint/fold fits total).

| Endpoint | Labels | Papers | MAE (pp) | RMSE (pp) | R² | Score |
|---|---:|---:|---:|---:|---:|---:|
| mass_loss_percent | 2151 | 138 | 28.278 | 34.113 | -0.106 | 71.722 |
| depolymerization_percent | 1782 | 118 | 28.156 | 33.487 | -0.022 | 71.844 |
| conversion_percent | 1310 | 6 | 34.397 | 35.001 | -56.872 | 65.603 |

R² is negative on every endpoint: these restricted-input results do not demonstrate
useful cross-paper generalization. Conversion is exploratory and dominated by one
paper. Scores are 100 minus MAE, not accuracy percentages.

[Complete verified results, OOF predictions and inner-selection audits](../../results/biodegradation/v0.1.0/models/biodegradation_seqpoly.json).
