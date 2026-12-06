# Meme moderation: Phase 3 results, 5 December 2026

Dataset: 3,000 memes (1,500 offensive / 1,500 not), 35 near-duplicates grouped, no label conflicts.
Split 2,100 train / 450 validation / 450 test, 50/50 in each. Every cutoff chosen on validation.
Features: CLIP ViT-B/32 image vector (512) + mean-pooled vector of the active text model
(mBERT, `finetuned_model_mbert`) on the OCR caption. Classifier: class-weighted logistic regression.

## Test set (450 memes, never used for training or cutoffs)

| Setup | Trained | Accuracy | Precision | Recall | F1 | Macro-F1 | ROC-AUC |
|---|---|---|---|---|---|---|---|
| Zero-shot CLIP | no | 58.0% | 56.0% | 74.2% | 63.9% | 0.569 | 0.606 |
| Text only, current app (cutoff from validation) | no | 62.0% | 60.6% | 68.9% | 64.5% | 0.618 | 0.643 |
| Text only, current app (live cutoff 0.8) | no | 55.8% | 65.1% | 24.9% | 36.0% | 0.511 | 0.643 |
| Picture only | yes | 70.2% | 75.7% | 59.6% | 66.7% | 0.699 | 0.806 |
| Text only (OCR) | yes | 63.6% | 63.7% | 63.1% | 63.4% | 0.636 | 0.688 |
| **Combined (OCR)** (saved to `meme_model/`) | yes | **74.0%** | **75.7%** | **70.7%** | **73.1%** | **0.740** | **0.822** |
| Text only, human captions (reference) | yes | 72.9% | 78.5% | 63.1% | 70.0% | 0.726 | 0.840 |
| Combined, human captions (reference) | yes | 78.0% | 83.5% | 69.8% | 76.0% | 0.779 | 0.873 |

The combined model beats zero-shot CLIP and the current text path, so the roadmap's first success
criterion is met. The "human captions" rows are not deployable; they show the most that better OCR could add.

## OCR (Tesseract 5.4, mal+eng, tessdata_best) against the human-typed captions

| Caption language | Memes | Mean CER | Median CER |
|---|---|---|---|
| Malayalam | 2,147 | 60.0% | 62.2% |
| Manglish | 693 | 49.7% | 49.6% |
| English | 156 | 36.9% | 30.8% |
| All | 3,000 | 56.4% | 58.9% |

All far above the roadmap's 25% limit. With perfect captions the text-only model goes from 0.636 to
0.726 macro-F1 and the combined model from 0.740 to 0.779.

## Other findings
- Learning curve (combined, test macro-F1): 525 images 0.712, 1,050 0.722, 1,575 0.727, 2,100 0.740.
  Still rising slowly; more data would help a little, better OCR more.
- The live text path at its 0.8 cutoff catches only 25% of offensive memes; most offensive memes are
  offensive through context, not slurs.
- By caption language (combined): Malayalam F1 0.75, Manglish 0.71, English 0.46 (only 27 test memes).
- 117 test mistakes listed in `results/meme_test_errors.csv` for error analysis.

Figures: `results/meme_model_comparison.png`, `results/meme_confusion_combined.png`,
`results/meme_confusion_text-only.png`, `results/meme_learning_curve.png`. All numbers: `results/meme_results.json`.
