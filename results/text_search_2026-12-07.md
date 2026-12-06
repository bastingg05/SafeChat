# Learning-rate search for MuRIL and mBERT (7 December 2026)

Same training data and recipe as run 2 (43,910 sentences, 5 classes, word embeddings frozen, RTX 3050 4 GB).
Searched: learning rate 3e-5 and 5e-5, 3 epochs, a checkpoint after every epoch, for BOTH models (same budget).
Run 2 (lr 2e-5, 2 epochs) competed as a candidate. Every choice — learning rate, epoch, threshold — was made on the
real comments of the validation split only (536 comments, 72 offensive). The winners were then scored once on the
test sets. Tables: `results/search_validation_2026-12-07.csv` (selection), `results/search_test_eval_2026-12-07.csv` (test).

## Selection on validation (best offensive F1 at a tuned cutoff)

| Model | Winner | Validation F1 | Validation ROC-AUC |
|---|---|---|---|
| MuRIL | lr 3e-5, epoch 3 | **0.922** | **0.978** |
| mBERT | lr 5e-5, epoch 3 | 0.897 | 0.974 |
| (MuRIL run 2 / mBERT run 2) | | 0.873 / 0.867 | 0.956 / 0.976 |

## Test results of the two winners (scored once)

Held-out real comments (2,549, 284 offensive), model only, cutoff 0.5:

| Metric | MuRIL tuned | mBERT tuned |
|---|---|---|
| Accuracy | 96.63% | **96.78%** |
| Precision | 0.872 | **0.939** |
| Recall | **0.817** | 0.761 |
| F1 | **0.844** | 0.841 |
| Macro F1 | **0.912** | 0.911 |
| ROC-AUC | **0.967** | 0.940 |

Full app (preprocessing + keyword gates, cutoff tuned on validation: MuRIL 0.9, mBERT 0.1):

| Test set | MuRIL tuned F1 (found / safe flagged) | mBERT tuned F1 (found / safe flagged) |
|---|---|---|
| Held-out real | **0.765** (215/284, 63) | 0.738 (213/284, 80) |
| DravidianCodeMix test | 0.336 (24/79, 40) | **0.340** (32/79, 77) |
| v2 test | 0.457 (254/799, 59) | **0.470** (266/799, 68) |

ROC-AUC (threshold-free ranking quality), MuRIL tuned vs mBERT tuned: held-out real 0.967 vs 0.940,
DravidianCodeMix 0.868 vs 0.828, v2 test 0.721 vs 0.684 — MuRIL is ahead on all three real test sets.

## Notes

- The searched mBERT (chosen on validation) is not better on the tests than mBERT run 2; the app keeps mBERT run 2.
  Picking run 2 because of its test scores would be choosing on the test set, so the fair comparison is the two
  validation winners above.
- The validation set has only 72 offensive comments, so cutoffs chosen there are approximate (the app cutoffs 0.9
  for MuRIL and 0.1 for mBERT are what validation picked, not what the test sets would favour).
- The app's MuRIL (`finetuned_model`) is now MuRIL tuned; run 2 is kept in `finetuned_model_muril_run2/`.
