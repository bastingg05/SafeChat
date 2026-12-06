# Meme model: Tesseract captions vs Surya captions (2026-12-06)

Same 3,000 memes, same split (2,100 / 450 / 450), same models; only the OCR captions changed.
Surya OCR 0.17.1 on GPU (RTX 3050 4 GB), about 2.1 s per image; HTML tags in its output removed.

## Caption error (CER against human-typed captions, all 3,000 memes)

| | Tesseract (6 passes) | Surya |
|---|---|---|
| All | 56.4% | **28.4%** |
| Malayalam (2,147) | 60.0% | **27.9%** |
| Manglish (693) | 49.7% | **26.8%** |
| English (156) | 36.9% | 41.9% |

## Test macro-F1 (450 memes, cutoffs chosen on validation)

| Model | Tesseract | Surya | Human captions (ceiling) |
|---|---|---|---|
| Text only (trained) | 0.636 | **0.705** | 0.726 |
| Combined picture + text (trained) | 0.740 | **0.755** | 0.779 |
| Current text app, cutoff tuned on validation | 0.618 | **0.757** | |
| Current text app, live cutoff 0.8 | 0.511 | 0.626 | |
| ROC-AUC, combined | 0.822 | **0.853** | 0.873 |

Surya closes about 40% of the gap between Tesseract and perfect captions for the combined model
and about 77% of it for text only.

## Deployment state

- The app uses Surya (`config.OCR_ENGINE = "surya"`) through `ocr_service.py`, a local service on port 5055
  running in the OCR environment, and then `meme_model/meme_classifier_surya.joblib`.
- If the service is not running, it falls back to Tesseract and `meme_model/meme_classifier.joblib`
  (the Tesseract-trained model). It retries Surya after a minute.
- Tesseract index: `datasets/memes/meme_index_tesseract.csv`. Surya reads: `datasets/memes/ocr_surya.csv`.

## Live check through the chat server (/api/send_image)

- 30 test-split memes (15 offensive, 15 not): 26 correct, all read by Surya. Median 3.5 s per image
  including everything; the first image after start is slower (about 18 s).
- Service stopped: 4 memes all read by Tesseract with the Tesseract model, 3 correct.
- The test messages and uploads were removed afterwards.
