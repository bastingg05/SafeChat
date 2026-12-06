# Text model: honest baseline (Phase 0), 5 December 2026

Model: mBERT (`bert-base-multilingual-cased`) fine-tuned into `./finetuned_model_mbert`
Training: `train_model.py` on `datasets/train_only.csv` (new split, user corrections in training only),
2 epochs, RTX 3050 4 GB, word embeddings frozen (86M of 178M parameters trained), 13.5 min.
Threshold: fixed `OFFENSIVE_THRESHOLD = 0.8` from `config.py` (not tuned on any test set).
Binary scoring: Offensive = Profanity / Off_target_group / Off_target_ind.

| Test set | Size | Accuracy | Precision | Recall | F1 (offensive) |
|---|---|---|---|---|---|
| `test_holdout.csv` (97% synthetic template sentences) | 8,039 | 98.52% | 99.66% | 97.30% | 98.46% |
| DravidianCodeMix-2020 Malayalam test (real, human-labelled, unseen) | 2,001 | 81.01% | 6.63% | 29.11% | 10.80% |

Reading: the model has learned the synthetic templates almost perfectly but does not transfer to
real comments. On real data it flags ~17% of safe comments and finds 23 of 79 offensive ones.
Main cause: the training pool contains only two labels (Not_offensive, Profanity) and almost no
real comments. Next step: add the real DravidianCodeMix training split (16,010 comments, all 5 labels).

## Run 2: real comments added (same day)

`create_holdout.py` now adds the DravidianCodeMix-2020 Malayalam TRAIN + DEV splits (18,009 real,
human-labelled comments, all 5 labels) to the split pool. Its TEST split stays out of training
(1,364 duplicate comments that also occur in the test split were removed). Same model settings,
GPU, 17 min. The run-1 model is backed up in
`C:\Users\basti\SafeChat_backup_2026-12-05\mbert_baseline_synthetic_only`.

| Test set | Size | Accuracy | Precision | Recall | F1 (offensive) |
|---|---|---|---|---|---|
| `test_holdout.csv` (now ~22% real comments) | 10,372 | 97.21% | 98.61% | 94.11% | 96.31% |
| DravidianCodeMix-2020 Malayalam test (unchanged, unseen) | 2,001 | **95.35%** | **38.71%** | **30.38%** | **34.04%** |

On the real test set, F1 tripled (10.8% → 34.0%) and false alarms dropped from ~17% to ~2% of safe
comments. Recall barely moved (23 → 24 of 79 offensive comments found): there are still only ~570 real
offensive examples for training, against ~20,000 synthetic Profanity templates. The holdout numbers
are not comparable between runs because the holdout itself changed.

Charts: `confusion_matrix_human.png`, `confidence_histogram_human.png` (holdout);
`results/confusion_matrix_unseen.png`, `results/confidence_histogram_unseen.png` (real test).
