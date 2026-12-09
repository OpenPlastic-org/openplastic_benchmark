# Ridge–Forest–Boosting Ensemble (degradation)

Historical name: `Biodegradation-SeqPoly`.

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
.venv/bin/python scripts/evaluate_unified_degradation.py --model biodegradation_seqpoly
.venv/bin/python scripts/verify_biodegradation_results.py --version v0.0.11
.venv/bin/python scripts/make_biodegradation_leaderboard.py --version v0.0.11
```

## Full evaluation

Each endpoint completes every split fold that carries its labels; each of the 5,243
labels has one OOF prediction in every repeat (41 endpoint/fold fits total, because four
shared folds contain no conversion papers).

| Endpoint | Labels | Papers | MAE (pp) | RMSE (pp) | R² | Score |
|---|---:|---:|---:|---:|---:|---:|
| mass_loss_percent | 2151 | 138 | 27.949 | 33.662 | -0.077 | 72.051 |
| depolymerization_percent | 1782 | 118 | 28.926 | 34.211 | -0.066 | 71.074 |
| conversion_percent | 1310 | 6 | 33.753 | 34.033 | -55.400 | 66.247 |

R² is negative on every endpoint: these restricted-input results do not demonstrate
useful cross-paper generalization. Conversion is exploratory and dominated by one
paper. Scores are 100 minus MAE, not accuracy percentages.

[Complete verified results, OOF predictions and inner-selection audits](../../results/biodegradation/v0.0.11/models/biodegradation_seqpoly.json).
