"""
ocr_eval.py
-----------
Measures OCR accuracy on memes whose captions you typed by hand.

  python ocr_eval.py <dataset_folder> datasets/memes/ocr_truth.csv

ocr_truth.csv has two columns (UTF-8):  image_path,true_text
  image_path = the same relative path as in meme_index.csv
  true_text  = the caption exactly as written in the meme (Malayalam script or Manglish)

Prints the character error rate (CER) and word error rate (WER) for Malayalam-script and
Manglish captions separately, and writes results/ocr_eval.csv with every read.
Guide: CER below ~10% = keep Tesseract; above ~25% = try another OCR engine.
"""
import os
import sys

import jiwer
import pandas as pd

import image_moderation as im


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    root, truth_csv = sys.argv[1], sys.argv[2]
    truth = pd.read_csv(truth_csv, encoding="utf-8").dropna()
    rows = []
    for path, true in zip(truth["image_path"], truth["true_text"]):
        frames = im.normalise(os.path.join(root, path))
        read, conf = im.ocr(frames[0])
        true_n = im.normalise_malayalam(str(true)).lower()
        read_n = read.lower() or " "
        script = "malayalam" if any("ഀ" <= ch <= "ൿ" for ch in true_n) else "manglish"
        rows.append({"image_path": path, "script": script, "true_text": true, "ocr_text": read,
                     "confidence": round(conf, 1),
                     "cer": min(1.0, jiwer.cer(true_n, read_n)), "wer": min(1.0, jiwer.wer(true_n, read_n))})
    df = pd.DataFrame(rows)
    os.makedirs("results", exist_ok=True)
    df.to_csv(os.path.join("results", "ocr_eval.csv"), index=False, encoding="utf-8")
    summary = df.groupby("script").agg(images=("cer", "size"), mean_cer=("cer", "mean"),
                                       median_cer=("cer", "median"), mean_wer=("wer", "mean"))
    summary.loc["all"] = [len(df), df["cer"].mean(), df["cer"].median(), df["wer"].mean()]
    print((summary * [1, 100, 100, 100]).round(1).rename(columns=lambda c: c if c == "images" else c + " %"))
    print("\nEvery read: results/ocr_eval.csv")


if __name__ == "__main__":
    main()
