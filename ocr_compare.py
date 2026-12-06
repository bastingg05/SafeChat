"""
ocr_compare.py
--------------
Compares OCR engines on the same fixed set of memes, against the human-typed captions in
datasets/memes/meme_index.csv (column true_text, made by prepare_meme_dataset.py).

  python ocr_compare.py <dataset_folder> --engine tesseract_current [--n 300]
  python ocr_compare.py --summary

Each run writes results/ocr_compare/<engine>.csv (every read) and adds a line to
results/ocr_compare/summary.csv: character error rate (CER) per caption language and seconds per image.
Engines that need other packages (Surya, EasyOCR ...) can run from a separate Python environment;
this file only needs pandas, jiwer, Pillow, numpy (and the engine's own package).
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
from PIL import Image

INDEX = os.path.join("datasets", "memes", "meme_index.csv")
EVAL_SET = os.path.join("datasets", "memes", "ocr_eval_set.csv")
OUT = os.path.join("results", "ocr_compare")

_CHILLU = {"ണ്‍": "ൺ", "ന്‍": "ൻ", "ര്‍": "ർ", "ല്‍": "ൽ", "ള്‍": "ൾ", "ക്‍": "ൿ"}


def norm(text):
    """Same normalisation for truth and reads: atomic chillus, no joiners, '/' as space, lower case."""
    text = str(text)
    for old, new in _CHILLU.items():
        text = text.replace(old, new)
    text = text.replace("‍", "").replace("‌", "").replace("/", " ")
    return " ".join(text.split()).lower()


def eval_set(n):
    """Fixed, stratified sample (same images for every engine)."""
    if os.path.exists(EVAL_SET):
        return pd.read_csv(EVAL_SET, encoding="utf-8")
    df = pd.read_csv(INDEX, encoding="utf-8")
    df = df[df["true_text"].fillna("").str.strip() != ""]
    quota = {"Malayalam": int(n * 0.5), "Manglish": int(n * 0.35), "English": n - int(n * 0.5) - int(n * 0.35)}
    parts = [df[df["language"] == lang].sample(min(k, (df["language"] == lang).sum()), random_state=11)
             for lang, k in quota.items()]
    out = pd.concat(parts)[["image_path", "language", "true_text"]]
    out.to_csv(EVAL_SET, index=False, encoding="utf-8")
    return out


# ─────────────────────────────────────────────
# Engines: each takes a PIL RGB image and returns the text read.
# ─────────────────────────────────────────────
def _tess(cfg):
    import image_moderation as im

    def run(img):
        if cfg == "current":
            return im.ocr(img)[0]
        import pytesseract
        prepared = img.convert("L") if cfg.get("raw") else im._ocr_candidates(img)[0]
        data = pytesseract.image_to_data(prepared, lang=cfg["lang"], config=f"--psm {cfg['psm']}",
                                         output_type=pytesseract.Output.DICT)
        words = [w.strip() for w, c in zip(data["text"], data["conf"])
                 if w.strip() and float(c) >= cfg["min_conf"] and (cfg["min_conf"] == 0 or im._clean_token(w.strip()))]
        return im.normalise_malayalam(" ".join(words))
    return run


def _surya():
    from surya.foundation import FoundationPredictor
    from surya.recognition import RecognitionPredictor
    from surya.detection import DetectionPredictor
    det, rec = DetectionPredictor(), RecognitionPredictor(FoundationPredictor())

    def run(img):
        pred = rec([img], det_predictor=det)[0]
        from ocr_index_surya import clean       # Surya writes <br>, <b>, <u> ... into its text
        return clean(" ".join(line.text for line in pred.text_lines))
    return run


def _easyocr():
    import easyocr
    reader = easyocr.Reader(["ml", "en"], gpu=True)

    def run(img):
        return " ".join(reader.readtext(np.array(img), detail=0, paragraph=True))
    return run


ENGINES = {
    "tesseract_current": lambda: _tess("current"),
    "tesseract_1pass": lambda: _tess({"lang": "mal+eng", "psm": 6, "min_conf": 60}),
    "tesseract_1pass_conf30": lambda: _tess({"lang": "mal+eng", "psm": 6, "min_conf": 30}),
    "tesseract_raw_noconf": lambda: _tess({"lang": "mal+eng", "psm": 6, "min_conf": 0, "raw": True}),
    "tesseract_raw_psm11": lambda: _tess({"lang": "mal+eng", "psm": 11, "min_conf": 30, "raw": True}),
    "surya": _surya,
    "easyocr": _easyocr,
}


def first_frame(path):
    img = Image.open(path)
    img.seek(0)
    return img.convert("RGB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?")
    ap.add_argument("--engine", choices=list(ENGINES))
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if args.summary:
        print(pd.read_csv(os.path.join(OUT, "summary.csv")).to_string(index=False))
        return
    import jiwer

    sample = eval_set(args.n)
    run = ENGINES[args.engine]()
    run(first_frame(os.path.join(args.folder, sample["image_path"].iloc[0])))   # warm-up (model loading)
    rows = []
    for i, r in enumerate(sample.itertuples(), 1):
        img = first_frame(os.path.join(args.folder, r.image_path))
        t = time.perf_counter()
        read = run(img)
        dt = time.perf_counter() - t
        tn, rn = norm(r.true_text), norm(read)
        rows.append({"image_path": r.image_path, "language": r.language, "true_text": r.true_text, "read": read,
                     "cer": min(1.0, jiwer.cer(tn, rn)) if rn else 1.0, "seconds": round(dt, 3)})
        if i % 50 == 0:
            print(f"  {args.engine}: {i}/{len(sample)}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, f"{args.engine}.csv"), index=False, encoding="utf-8")
    line = {"engine": args.engine, "images": len(df), "cer_all": df["cer"].mean()}
    for lang in ("Malayalam", "Manglish", "English"):
        line[f"cer_{lang}"] = df.loc[df["language"] == lang, "cer"].mean()
    line["sec_per_image"] = df["seconds"].mean()
    line = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in line.items()}
    summ = os.path.join(OUT, "summary.csv")
    old = pd.read_csv(summ) if os.path.exists(summ) else pd.DataFrame()
    old = old[old.get("engine", pd.Series(dtype=str)) != args.engine] if len(old) else old
    pd.concat([old, pd.DataFrame([line])]).to_csv(summ, index=False)
    print(pd.DataFrame([line]).to_string(index=False))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
