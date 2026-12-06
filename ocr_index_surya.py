"""
ocr_index_surya.py
------------------
Re-reads the captions of every meme in datasets/memes/meme_index.csv with Surya OCR
(about half the character error rate of Tesseract on Malayalam, see results/ocr_compare/).

Runs from the separate OCR environment (Surya needs transformers 4.x):
  C:\\Users\\basti\\venvs\\ocr\\Scripts\\python.exe ocr_index_surya.py <dataset_folder>          # read (resumable)
  python ocr_index_surya.py --apply      # put the Surya reads into meme_index.csv (Tesseract copy kept)

Reads go to datasets/memes/ocr_surya.csv, saved every batch, so a stopped run carries on where it was.
"""
import argparse
import html
import os
import re
import sys
import time

import pandas as pd
from PIL import Image

INDEX = os.path.join("datasets", "memes", "meme_index.csv")
READS = os.path.join("datasets", "memes", "ocr_surya.csv")
TESS_COPY = os.path.join("datasets", "memes", "meme_index_tesseract.csv")


_TAG = re.compile(r"</?[a-zA-Z][^>]*>")


def clean(text):
    """Surya writes line breaks and styling as HTML (<br>, <b>, <u>, <mark> ...): keep the words only."""
    text = re.sub(r"<br\s*/?>", " ", str(text), flags=re.I)
    return " ".join(html.unescape(_TAG.sub(" ", text)).split())


def first_frame(path):
    img = Image.open(path)
    img.seek(0)
    return img.convert("RGB")


def read_all(folder, batch):
    from surya.foundation import FoundationPredictor
    from surya.recognition import RecognitionPredictor
    from surya.detection import DetectionPredictor
    det, rec = DetectionPredictor(), RecognitionPredictor(FoundationPredictor())

    paths = pd.read_csv(INDEX, encoding="utf-8")["image_path"].tolist()
    done = pd.read_csv(READS, encoding="utf-8", keep_default_na=False) if os.path.exists(READS) else \
        pd.DataFrame(columns=["image_path", "ocr_text", "ocr_conf"])
    todo = [p for p in paths if p not in set(done["image_path"])]
    print(f"{len(done)} already read, {len(todo)} to go", flush=True)
    t0 = time.time()
    for s in range(0, len(todo), batch):
        chunk = todo[s:s + batch]
        preds = rec([first_frame(os.path.join(folder, p)) for p in chunk], det_predictor=det)
        rows = []
        for p, pred in zip(chunk, preds):
            lines = [ln for ln in pred.text_lines if ln.text.strip()]
            text = " ".join(ln.text.strip() for ln in lines)
            conf = 100 * sum(ln.confidence for ln in lines) / len(lines) if lines else 0.0
            rows.append({"image_path": p, "ocr_text": text, "ocr_conf": round(conf, 1)})
        done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
        done.to_csv(READS, index=False, encoding="utf-8")
        n = s + len(chunk)
        rate = (time.time() - t0) / n
        print(f"  Surya {len(done)}/{len(paths)}  {rate:.2f} s/image, ~{rate * (len(todo) - n) / 60:.0f} min left",
              flush=True)


def apply():
    df = pd.read_csv(INDEX, encoding="utf-8")
    reads = pd.read_csv(READS, encoding="utf-8", keep_default_na=False).set_index("image_path")
    missing = set(df["image_path"]) - set(reads.index)
    if missing:
        sys.exit(f"{len(missing)} memes have no Surya read yet; finish the read first.")
    if not os.path.exists(TESS_COPY):
        df.to_csv(TESS_COPY, index=False, encoding="utf-8")
        print("Tesseract index kept as", TESS_COPY)
    df["ocr_text"] = df["image_path"].map(reads["ocr_text"]).fillna("").astype(str).map(clean)
    df["ocr_conf"] = df["image_path"].map(reads["ocr_conf"])
    df["script"] = ["malayalam" if any("ഀ" <= ch <= "ൿ" for ch in t)
                    else ("latin" if t.strip() else "none") for t in df["ocr_text"]]
    df.to_csv(INDEX, index=False, encoding="utf-8")
    print("meme_index.csv now holds Surya reads:", df["script"].value_counts().to_dict())


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    apply() if a.apply else read_all(a.folder, a.batch)
